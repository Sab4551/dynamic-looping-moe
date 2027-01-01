#!/usr/bin/env python3
"""Paper 1 follow-up: expert-parallel serving throughput for a real looped MoE.

ADDITIONAL WORK. Does not change the paper or earlier results.

Model: Kameshr/looped-moe-gpt2-reasoning, real checkpoint.
Exit: the model's own capacity router only. No synthetic depths.
Experts: the 8 routed experts are split across ranks. Tokens are dispatched to the
rank that owns each selected expert, and expert outputs are sent back.

Policies while generating tokens:
  static      every sequence runs all 3 loop passes; exited tokens are still computed;
              the batch waits until every sequence finishes.
  barrier     a sequence stops looping when its own real exit gate has exited every token;
              exited tokens are not recomputed; the batch still waits for the deepest sequence.
  fscpq       same real-gate stopping and skip as barrier, but a finished sequence frees its
              slot and a waiting sequence is admitted immediately.
  fscpq_res   fscpq plus a reservation floor of slots for newly admitted sequences.

Limit: shorter-remaining-depth priority needs the depth before the loops run.
The real gate only reveals exit as the loops run, so this serving path does not use
future depth. Refill and reservation are applied. Queue order is admission order.

tok/s = generated tokens / timed wall seconds, after warmup.
On CPU this is CPU tok/s, not GPU tok/s.
Each run writes a new folder and never overwrites an earlier run.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
SETUP = Path(os.environ.get("MOE_SETUP_DIR", "/workspace/moe-test-setup"))
MODEL_SRC = Path(os.environ.get("MOE_MODEL_SRC", str(SETUP / "model_source" / "kameshr" / "src" / "src")))
MODEL_CFG = Path(os.environ.get("MOE_MODEL_CFG", str(SETUP / "model_source" / "kameshr" / "config.yaml")))
WEIGHTS = Path(os.environ.get("MOE_WEIGHTS", str(SETUP / "weights" / "checkpoint.pt")))
EXPECTED_WEIGHTS_SHA = "b81a446683f594ccc88d956e705626d7ad44fa2c1afaeab772f8fb91b78e3c63"
MODEL_ID = "Kameshr/looped-moe-gpt2-reasoning"

PROMPTS = [
    "The capital of France is",
    "If a train travels 60 miles in 2 hours, its average speed is",
    "Water freezes at a temperature of",
    "The largest planet in the solar system is",
]
POLICIES = ("static", "barrier", "fscpq", "fscpq_res")
STOP_STRINGS = ("\n\n",)
EOS_TOKEN_ID = 50256

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else ["empty"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def gpu_mem_mb():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return None


def default_out_root() -> Path:
    if os.environ.get("MOE_SERVE_OUT_DIR"):
        return Path(os.environ["MOE_SERVE_OUT_DIR"])
    if Path("/kaggle/working").is_dir():
        return Path("/kaggle/working/moe-serving-followup")
    return HERE / "runs"


def make_run_dir(out, mode: str) -> Path:
    root = Path(out) if out else default_out_root()
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    base = stamp + "_" + mode.replace("-", "_")
    run = root / base
    n = 1
    while run.exists():
        run = root / (base + "_" + str(n))
        n += 1
    for sub in ("raw", "graphs", "results"):
        (run / sub).mkdir(parents=True)
    return run


def write_manifest(run: Path, label: str) -> None:
    lines = ["label: " + label, "run_dir: " + str(run), ""]
    for p in sorted(run.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.txt":
            lines.append(sha256(p) + "  " + str(p.relative_to(run)) + "  " + str(p.stat().st_size) + " bytes")
    write_text(run / "MANIFEST.txt", "\n".join(lines) + "\n")


def check_manifest(run: Path) -> dict:
    man = run / "MANIFEST.txt"
    checked = 0
    bad = []
    for line in man.read_text().splitlines():
        parts = line.split()
        if len(parts) < 2 or len(parts[0]) != 64:
            continue
        digest, rel = parts[0], parts[1]
        p = run / rel
        checked += 1
        if not p.is_file() or sha256(p) != digest:
            bad.append(rel)
    return {"checked": checked, "bad": bad, "ok": checked > 0 and not bad}


def load_model_config_local(yaml_path: Path):
    import yaml
    sys.path.insert(0, str(MODEL_SRC))
    from looped_moe_gpt2.model.config import (
        AttentionConfig, LoopConfig, MambaConfig, MixerType, ModelConfig, MoEConfig,
        PositionEncodingType, RouterConfig, SharingPattern,
    )
    raw = yaml.safe_load(yaml_path.read_text())
    m = dict(raw["model"])
    att = m.pop("attention", {})
    moe = m.pop("moe", {})
    loop = m.pop("loop", {})
    mamba = m.pop("mamba", None)
    router = loop.pop("router", None)
    if "position_encoding" in m:
        m["position_encoding"] = PositionEncodingType(m["position_encoding"])
    if "mixer_type" in m:
        m["mixer_type"] = MixerType(m["mixer_type"])
    if "sharing_pattern" in loop:
        loop["sharing_pattern"] = SharingPattern(loop["sharing_pattern"])
    if router is not None:
        loop["router"] = RouterConfig(**router)
    return ModelConfig(
        attention=AttentionConfig(**att),
        moe=MoEConfig(**moe),
        loop=LoopConfig(**loop),
        mamba=MambaConfig(**mamba) if mamba is not None else None,
        **m,
    )



def _patch_eval_router(router_cls):
    """Keep the real hard exit decision. Skip the training-only soft threshold.

    In eval, gpt.py uses active_mask, not soft_keep_prob, to write the loop update.
    The soft threshold is computed with torch.gather on a [batch, 1] index, and that
    gather failed on the GPU follow-up with storage size 0. The hard top-capacity
    mask below is the same calculation as the model router.
    """
    if getattr(router_cls, "_eval_gather_skipped", False):
        return

    def forward(self, x, active_mask, force_keep_all=False):
        scores = self.score_proj(x).squeeze(-1)
        masked_scores = scores.masked_fill(~active_mask, float("-inf"))
        if force_keep_all:
            next_active_mask = active_mask.clone()
            soft_keep_prob = active_mask.float()
            return next_active_mask, soft_keep_prob, torch.zeros((), device=x.device, dtype=x.dtype)
        num_active_per_batch = active_mask.sum(dim=-1)
        keep_count_per_batch = (num_active_per_batch.float() * self.capacity_ratio).ceil().long()
        keep_count_per_batch = keep_count_per_batch.clamp(min=0)
        sorted_indices = masked_scores.argsort(dim=-1, descending=True)
        rank = torch.empty_like(sorted_indices)
        rank.scatter_(
            dim=1,
            index=sorted_indices,
            src=torch.arange(x.shape[1], device=x.device).expand(x.shape[0], -1),
        )
        next_active_mask = rank < keep_count_per_batch.unsqueeze(-1)
        next_active_mask = next_active_mask & active_mask
        soft_keep_prob = next_active_mask.float()
        aux_loss = torch.zeros((), device=x.device, dtype=x.dtype)
        return next_active_mask, soft_keep_prob, aux_loss

    router_cls.forward = forward
    router_cls._eval_gather_skipped = True


def build_model(device: str, weights: Path):
    sys.path.insert(0, str(MODEL_SRC))
    from looped_moe_gpt2.model.gpt import LoopedMoEGPT
    from looped_moe_gpt2.model.router import AdaptiveDepthRouter
    _patch_eval_router(AdaptiveDepthRouter)
    cfg = load_model_config_local(MODEL_CFG)
    model = LoopedMoEGPT(cfg)
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    info = {
        "weights": str(weights),
        "checkpoint_step": ck.get("step") if isinstance(ck, dict) else None,
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
        "weights_sha256": sha256(weights),
        "param_count": sum(p.numel() for p in model.parameters()),
        "router_gated": bool(model.router_gated),
        "router_mechanism": getattr(model, "router_mechanism", None),
        "num_loops": int(cfg.loop.num_loops),
        "router_min_loops": int(getattr(model, "router_min_loops", -1)),
    }
    model.eval()
    model.to(device)
    return model, cfg, info


def tokenize(prompts):
    from transformers import GPT2TokenizerFast
    local = Path(__file__).resolve().parent / "gpt2_tokenizer"
    if (local / "vocab.json").is_file() and (local / "merges.txt").is_file():
        tok = GPT2TokenizerFast.from_pretrained(str(local), local_files_only=True)
    else:
        tok = GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
    ids = [tok(p)["input_ids"] for p in prompts]
    if any(len(x) == 0 for x in ids):
        raise RuntimeError("tokenizer returned empty token ids: " + str([len(x) for x in ids]))
    return ids, tok

def expert_owner(expert_id: int, world: int, n_experts: int) -> int:
    per = n_experts // world
    return min(expert_id // per, world - 1)


class ExpertParallel:
    def __init__(self, model, rank: int, world: int, device: str):
        self.model = model
        self.rank = rank
        self.world = world
        self.device = device
        self.bytes_sent = 0
        self.bytes_recv = 0
        self.dispatch_calls = 0
        self.tokens_dispatched = 0
        moe = self._any_moe()
        self.n_experts = int(moe.num_routed_experts)
        if self.n_experts % world != 0:
            raise RuntimeError("experts cannot be split evenly across ranks")
        self.local_experts = [
            e for e in range(self.n_experts) if expert_owner(e, world, self.n_experts) == rank
        ]

    def _moe_modules(self):
        mods = []
        for block in self.model.blocks:
            ff = block.feed_forward
            if hasattr(ff, "routed_experts"):
                mods.append(ff)
        if not mods:
            raise RuntimeError("no SparseMoE found")
        return mods

    def _any_moe(self):
        return self._moe_modules()[0]

    def _moe_index(self, moe) -> int:
        for i, mod in enumerate(self._moe_modules()):
            if mod is moe:
                return i
        raise RuntimeError("MoE module not found")

    def _local_expert_outputs(self, moe, x_flat):
        be = moe.routed_experts
        ids = self.local_experts
        hidden = torch.einsum("nh,ehi->eni", x_flat, be.fc_in_weight[ids]) + be.fc_in_bias[ids].unsqueeze(1)
        hidden = be.activation(hidden)
        out = torch.einsum("eni,eih->enh", hidden, be.fc_out_weight[ids]) + be.fc_out_bias[ids].unsqueeze(1)
        return out

    def moe_forward(self, moe, x):
        if self.rank != 0:
            raise RuntimeError("moe_forward is driven by rank 0")
        batch, seq, hidden = x.shape
        x_flat = x.reshape(-1, hidden)
        n = x_flat.shape[0]
        scores = moe.expert_centroids(x_flat)
        biased = scores + moe.routing_bias
        _, top_idx = torch.topk(biased, moe.top_k, dim=-1)
        top_scores = torch.gather(scores, dim=-1, index=top_idx)
        top_w = torch.softmax(top_scores, dim=-1)
        dense = torch.zeros(n, self.n_experts, device=x.device, dtype=top_w.dtype)
        dense.scatter_(dim=1, index=top_idx, src=top_w)

        expert_out = torch.zeros(self.n_experts, n, hidden, device=x.device, dtype=x.dtype)
        if self.world == 1:
            local = self._local_expert_outputs(moe, x_flat)
            for i, e in enumerate(self.local_experts):
                expert_out[e] = local[i]
        else:
            header = torch.tensor([1, n, hidden, self._moe_index(moe)], dtype=torch.long, device=self.device)
            dist.broadcast(header, src=0)
            payload = x_flat.contiguous()
            dist.broadcast(payload, src=0)
            self.bytes_sent += payload.numel() * payload.element_size() * (self.world - 1)
            local = self._local_expert_outputs(moe, payload)
            for i, e in enumerate(self.local_experts):
                expert_out[e] = local[i]
            for src in range(1, self.world):
                owners = [e for e in range(self.n_experts) if expert_owner(e, self.world, self.n_experts) == src]
                buf = torch.empty(len(owners), n, hidden, device=self.device, dtype=x.dtype)
                dist.recv(buf, src=src)
                self.bytes_recv += buf.numel() * buf.element_size()
                for i, e in enumerate(owners):
                    expert_out[e] = buf[i]
        self.dispatch_calls += 1
        self.tokens_dispatched += n
        output = torch.einsum("en,enh->nh", dense.T, expert_out)
        for shared in moe.shared_experts:
            output = output + shared(x_flat)
        return output.view(batch, seq, hidden)

    def worker_loop(self):
        moe = self._any_moe()
        while True:
            header = torch.zeros(4, dtype=torch.long, device=self.device)
            dist.broadcast(header, src=0)
            op = int(header[0].item())
            if op == 0:
                return
            n = int(header[1].item())
            hidden = int(header[2].item())
            moe_index = int(header[3].item())
            moe = self._moe_modules()[moe_index]
            payload = torch.empty(n, hidden, device=self.device, dtype=torch.float32)
            dist.broadcast(payload, src=0)
            self.bytes_recv += payload.numel() * payload.element_size()
            local = self._local_expert_outputs(moe, payload)
            dist.send(local.contiguous(), dst=0)
            self.bytes_sent += local.numel() * local.element_size()

    def stop_workers(self):
        if self.world == 1 or self.rank != 0:
            return
        header = torch.tensor([0, 0, 0, 0], dtype=torch.long, device=self.device)
        dist.broadcast(header, src=0)


def attention_queries(attn, x, query_mask):
    if query_mask is None or bool(query_mask.all()):
        return attn(x)
    sys.path.insert(0, str(MODEL_SRC))
    from looped_moe_gpt2.model.positional import apply_rope, build_rope_cache

    batch_size, seq_len, _ = x.shape
    cos, sin = build_rope_cache(
        seq_len=seq_len,
        rope_dim=attn.rope_head_dim,
        base=attn.rope_base,
        device=x.device,
        dtype=x.dtype,
    )
    kv_latent = attn.kv_down_proj(x)
    kv_nope = attn.kv_up_proj(kv_latent)
    kv_nope = kv_nope.view(batch_size, seq_len, attn.num_heads, 2, attn.nope_head_dim)
    k_nope, v = kv_nope.unbind(dim=3)
    k_nope = k_nope.transpose(1, 2)
    v = v.transpose(1, 2)
    k_rope = attn.k_rope_proj(x).unsqueeze(1).expand(-1, attn.num_heads, -1, -1)
    k_rope = apply_rope(k_rope, cos, sin)
    q_latent = attn.q_down_proj(x)
    q = attn.q_up_proj(q_latent).view(batch_size, seq_len, attn.num_heads, attn.head_dim)
    q = q.transpose(1, 2)
    q_nope, q_rope = q.split([attn.nope_head_dim, attn.rope_head_dim], dim=-1)
    q_rope = apply_rope(q_rope, cos, sin)
    k = torch.cat([k_nope, k_rope], dim=-1)
    q = torch.cat([q_nope, q_rope], dim=-1)

    scale = q.shape[-1] ** -0.5
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    causal = torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool).tril()
    scores = scores.masked_fill(~causal, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    full = torch.matmul(probs, v)
    mask = query_mask[:, None, :, None]
    out = torch.where(mask, full, torch.zeros_like(full))
    out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, attn.num_heads * attn.nope_head_dim)
    out = attn.out_proj(out)
    return attn.resid_dropout(out)


def block_forward(ep, block, x, iteration_idx, query_mask, compute_all_tokens: bool):
    def norm1(t):
        return block.norm1(t, iteration_idx) if block.use_iter_adaln else block.norm1(t)

    def norm2(t):
        return block.norm2(t, iteration_idx) if block.use_iter_adaln else block.norm2(t)

    if compute_all_tokens or query_mask is None or bool(query_mask.all()):
        attn_out = block.attention(norm1(x))
        x_attn = x + attn_out
        ff = ep.moe_forward(block.feed_forward, norm2(x_attn))
        return x_attn + ff

    attn_out = attention_queries(block.attention, norm1(x), query_mask)
    x_attn = x + attn_out * query_mask.unsqueeze(-1).to(x.dtype)
    b, s, h = x_attn.shape
    flat_mask = query_mask.reshape(-1)
    idx = flat_mask.nonzero(as_tuple=False).squeeze(-1)
    ff_full = torch.zeros_like(x_attn)
    if idx.numel() > 0:
        gathered = norm2(x_attn).reshape(-1, h).index_select(0, idx).unsqueeze(0)
        ff_active = ep.moe_forward(block.feed_forward, gathered).squeeze(0)
        scattered = torch.zeros(b * s, h, device=x.device, dtype=x.dtype)
        scattered.index_copy_(0, idx, ff_active)
        ff_full = scattered.view(b, s, h)
    return x_attn + ff_full

class SeqState:
    def __init__(self, req_id: int, prompt_index: int, ids):
        self.req_id = req_id
        self.prompt_index = prompt_index
        self.ids = list(ids)
        self.generated = []
        self.done = False
        self.phase = "new"
        self.x = None
        self.active = None
        self.exit_iter = None
        self.loop_i = 0
        self.loops_done = 0
        self.stop_reason = None


def embed(model, ids, device: str):
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    x = model.token_embedding(inp)
    if model.use_learned_pos_emb:
        positions = torch.arange(len(ids), device=device)
        x = x + model.position_embedding(positions)
    return model.embedding_dropout(x)


def prefix_suffix_indices(model):
    prefix = [idx for idx, it in model.loop_plan[: model.config.loop.num_unique_prefix_layers] if it is None]
    body = next(idx for idx, it in model.loop_plan if it is not None)
    suffix = [
        idx
        for idx, it in model.loop_plan[model.config.loop.num_unique_prefix_layers + model.config.loop.num_loops :]
        if it is None
    ]
    return prefix, body, suffix


@torch.no_grad()
def native_logits_and_exits(model, ids, device: str):
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    logits, _ = model(inp)
    return logits.detach().float().cpu(), model.last_exit_iteration.detach().cpu()


@torch.no_grad()
def ep_full_forward(ep, model, ids, device: str, skip_exited: bool):
    prefix, body, suffix = prefix_suffix_indices(model)
    x = embed(model, ids, device)
    for bi in prefix:
        x = block_forward(ep, model.blocks[bi], x, None, None, True)
    batch, seq, _ = x.shape
    active = torch.ones(batch, seq, dtype=torch.bool, device=device)
    exit_iteration = torch.full((batch, seq), -1, dtype=torch.long, device=device)
    for iteration_idx in range(model.config.loop.num_loops):
        compute_all = (not skip_exited) or bool(active.all())
        block_out = block_forward(ep, model.blocks[body], x, iteration_idx, active, compute_all)
        force_keep_all = iteration_idx < model.router_min_loops
        next_active, _soft, _aux = model.routers[iteration_idx](x, active, force_keep_all=force_keep_all)
        keep = active.float().unsqueeze(-1)
        x = x + keep * (block_out - x)
        newly = active & ~next_active
        exit_iteration = torch.where(newly, iteration_idx, exit_iteration)
        active = next_active
    exit_iteration = torch.where(exit_iteration == -1, model.config.loop.num_loops - 1, exit_iteration)
    for bi in suffix:
        x = block_forward(ep, model.blocks[bi], x, None, None, True)
    x = model.final_norm(x)
    logits = model.lm_head(x)
    return logits.detach().float().cpu(), exit_iteration.detach().cpu()


def hit_stop(tok, generated) -> str | None:
    if generated and generated[-1] == EOS_TOKEN_ID:
        return "eos"
    text = tok.decode(generated, skip_special_tokens=False)
    for s in STOP_STRINGS:
        if s in text:
            return "stop_string"
    return None


class SlotBank:
    def __init__(self, max_slots: int):
        self.max_slots = max_slots
        self.slots = [None] * max_slots

    def free_indices(self):
        return [i for i, s in enumerate(self.slots) if s is None]

    def occupied(self):
        return [s for s in self.slots if s is not None]

@torch.no_grad()
def serve_policy(ep, model, tok, prompt_ids, device, policy, max_new_tokens, max_slots, repeats):
    prefix, body, suffix = prefix_suffix_indices(model)
    num_loops = int(model.config.loop.num_loops)
    bank = SlotBank(max_slots)
    waiting = []
    waiting_cont = []
    req_id = 0
    for _rep in range(repeats):
        for pi, ids in enumerate(prompt_ids):
            waiting.append(SeqState(req_id, pi, ids))
            req_id += 1
    total_requests = len(waiting)
    finished = []
    step_rows = []
    exit_rows = []
    generated_tokens = 0
    starvation_steps = 0
    loop_passes_computed = 0
    step_index = 0

    def admit_from(queue, limit: int):
        admitted = []
        free = bank.free_indices()
        while limit > 0 and free and queue:
            seq = queue.pop(0)
            slot = free.pop(0)
            bank.slots[slot] = seq
            admitted.append(seq.req_id)
            limit -= 1
        return admitted

    def admit(limit: int):
        return admit_from(waiting, limit)

    def start_forward(seq):
        seq.x = embed(model, seq.ids, device)
        for bi in prefix:
            seq.x = block_forward(ep, model.blocks[bi], seq.x, None, None, True)
        b, s, _ = seq.x.shape
        seq.active = torch.ones(b, s, dtype=torch.bool, device=device)
        seq.exit_iter = torch.full((b, s), -1, dtype=torch.long, device=device)
        seq.loop_i = 0
        seq.loops_done = 0
        seq.phase = "loop"

    def finish_token(seq):
        nonlocal generated_tokens
        x = seq.x
        for bi in suffix:
            x = block_forward(ep, model.blocks[bi], x, None, None, True)
        x = model.final_norm(x)
        logits = model.lm_head(x)
        nxt = int(torch.argmax(logits[0, -1]).item())
        seq.generated.append(nxt)
        seq.ids.append(nxt)
        generated_tokens += 1
        ex = torch.where(seq.exit_iter[0] == -1, num_loops - 1, seq.exit_iter[0])
        for pos, e in enumerate(ex.tolist()):
            exit_rows.append({
                "policy": policy,
                "request_id": seq.req_id,
                "prompt_index": seq.prompt_index,
                "decode_index": len(seq.generated) - 1,
                "position": pos,
                "exit_iteration_0based": int(e),
                "exit_depth": int(e) + 1,
            })
        reason = hit_stop(tok, seq.generated)
        if reason is None and len(seq.generated) >= max_new_tokens:
            reason = "max_new_tokens"
        if reason is not None:
            seq.done = True
            seq.stop_reason = reason
            seq.phase = "done"
        else:
            seq.phase = "new"
        seq.x = None
        seq.active = None

    def sequence_loops_finished(seq) -> bool:
        if policy == "static":
            return seq.loops_done >= num_loops
        if seq.loops_done >= num_loops:
            return True
        if seq.active is not None and (not bool(seq.active.any())) and seq.loops_done > 0:
            return True
        return False

    guard = 0
    while len(finished) < total_requests:
        guard += 1
        if guard > 100000:
            raise RuntimeError("serving loop did not finish")

        if policy in ("static", "barrier"):
            if all(s is None for s in bank.slots) and waiting:
                admit(max_slots)
        elif policy == "fscpq":
            # Continuing sequences first, then new sequences.
            admit_from(waiting_cont, len(bank.free_indices()))
            admit_from(waiting, len(bank.free_indices()))
        else:
            # fscpq_res: keep a reservation floor for new sequences when any are waiting.
            free_count = len(bank.free_indices())
            floor = 0
            if waiting:
                floor = max(1, int(round(0.10 * max_slots)))
                floor = min(floor, free_count)
            admit_from(waiting_cont, max(0, free_count - floor))
            admit_from(waiting, len(bank.free_indices()))
            admit_from(waiting_cont, len(bank.free_indices()))

        occupied = bank.occupied()
        if not occupied:
            if not waiting and not waiting_cont:
                break
            if policy == "fscpq_res":
                admit_from(waiting, len(bank.free_indices()))
                admit_from(waiting_cont, len(bank.free_indices()))
            else:
                admit_from(waiting_cont, len(bank.free_indices()))
                admit_from(waiting, len(bank.free_indices()))
            occupied = bank.occupied()
            if not occupied:
                raise RuntimeError("no sequence admitted")

        new_ids = []
        for seq in occupied:
            if seq.phase == "new":
                start_forward(seq)
                new_ids.append(seq.req_id)

        ran = []
        for seq in list(occupied):
            if seq.phase != "loop":
                continue
            if sequence_loops_finished(seq):
                seq.phase = "emit"
                continue
            compute_all = policy == "static" or bool(seq.active.all())
            block_out = block_forward(ep, model.blocks[body], seq.x, seq.loop_i, seq.active, compute_all)
            force_keep_all = seq.loop_i < model.router_min_loops
            next_active, _soft, _aux = model.routers[seq.loop_i](
                seq.x, seq.active, force_keep_all=force_keep_all
            )
            keep = seq.active.float().unsqueeze(-1)
            seq.x = seq.x + keep * (block_out - seq.x)
            newly = seq.active & ~next_active
            seq.exit_iter = torch.where(newly, seq.loop_i, seq.exit_iter)
            seq.active = next_active
            seq.loops_done += 1
            seq.loop_i += 1
            loop_passes_computed += 1
            ran.append(seq.req_id)
            if sequence_loops_finished(seq):
                seq.phase = "emit"

        emitted = []
        for i, seq in enumerate(bank.slots):
            if seq is None or seq.phase != "emit":
                continue
            finish_token(seq)
            emitted.append(seq.req_id)
            if seq.done:
                finished.append(seq)
                bank.slots[i] = None
            elif policy in ("fscpq", "fscpq_res"):
                bank.slots[i] = None
                waiting_cont.append(seq)
            else:
                seq.phase = "held"

        if policy in ("static", "barrier"):
            held = [s for s in bank.slots if s is not None]
            if held and all(s.phase == "held" for s in held):
                for seq in held:
                    seq.phase = "new"

        new_frac = (len(new_ids) / max_slots) if max_slots else 0.0
        starving = len(waiting) > 0 and new_frac < 0.10 and policy in ("fscpq", "fscpq_res")
        if starving:
            starvation_steps += 1
        step_rows.append({
            "policy": policy,
            "step": step_index,
            "active_slots": len(bank.occupied()),
            "waiting": len(waiting) + len(waiting_cont),
            "finished_requests": len(finished),
            "new_request_ids": " ".join(str(i) for i in new_ids),
            "loop_request_ids": " ".join(str(i) for i in ran),
            "emitted_request_ids": " ".join(str(i) for i in emitted),
            "new_frac": new_frac,
            "starving": int(starving),
        })
        step_index += 1

    return {
        "policy": policy,
        "generated_tokens": generated_tokens,
        "requests": total_requests,
        "steps": step_index,
        "starvation_steps": starvation_steps,
        "loop_passes_computed": loop_passes_computed,
        "generated": [
            {
                "request_id": s.req_id,
                "prompt_index": s.prompt_index,
                "generated_ids": s.generated,
                "stop_reason": s.stop_reason,
            }
            for s in sorted(finished, key=lambda z: z.req_id)
        ],
        "exit_rows": exit_rows,
        "step_rows": step_rows,
    }

def sync(device: str):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def make_graphs(run: Path, summary: dict, exit_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    policies = [p["policy"] for p in summary["policies"]]
    toks = [p["tok_per_s"] for p in summary["policies"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(policies, toks)
    ax.set_ylabel(summary["tok_per_s_unit"])
    ax.set_title(summary["label"] + " throughput")
    fig.tight_layout()
    fig.savefig(run / "graphs" / "tok_s_by_policy.png", dpi=120)
    plt.close(fig)

    depths = [int(r["exit_depth"]) for r in exit_rows if r["policy"] == policies[0]]
    fig, ax = plt.subplots(figsize=(6, 4))
    if depths:
        bins = sorted(set(depths))
        ax.hist(depths, bins=[b - 0.5 for b in bins] + [bins[-1] + 0.5])
    ax.set_xlabel("exit depth (real gate)")
    ax.set_ylabel("token readings")
    ax.set_title("Exit depth, policy " + policies[0])
    fig.tight_layout()
    fig.savefig(run / "graphs" / "exit_depth_histogram.png", dpi=120)
    plt.close(fig)

    mem = [p["peak_rss_mb"] for p in summary["policies"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(policies, mem)
    ax.set_ylabel("peak RSS MB")
    ax.set_title("Memory by policy")
    fig.tight_layout()
    fig.savefig(run / "graphs" / "memory_by_policy.png", dpi=120)
    plt.close(fig)




class PowerSampler:
    """Sample GPU power with nvidia-smi when the platform provides it."""

    def __init__(self):
        self.samples = []
        self.available = False
        self.reason = None
        self._stop = threading.Event()
        self._thread = None
        self.policy = None

    def _read(self):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,power.draw,timestamp", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
        except FileNotFoundError:
            self.reason = "nvidia-smi is not installed"
            return []
        except Exception as exc:
            self.reason = "nvidia-smi failed: " + str(exc)
            return []
        if proc.returncode != 0:
            self.reason = (proc.stderr or proc.stdout or "nvidia-smi returned an error").strip()
            return []
        rows = []
        for line in proc.stdout.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 2:
                continue
            try:
                watts = float(parts[1])
            except ValueError:
                continue
            rows.append({
                "gpu_index": parts[0],
                "power_w": watts,
                "nvidia_timestamp": parts[2] if len(parts) > 2 else None,
                "time_local": dt.datetime.now().isoformat(timespec="milliseconds"),
                "policy": self.policy,
            })
        if rows:
            self.available = True
            self.reason = None
        elif self.reason is None:
            self.reason = "nvidia-smi returned no power readings"
        return rows

    def start(self):
        self._read()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.wait(0.5):
            self.samples.extend(self._read())

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=6)
        self.samples.extend(self._read())

    def as_json(self):
        return {
            "available": self.available,
            "reason_if_unavailable": None if self.available else self.reason,
            "sample_count": len(self.samples),
            "samples": self.samples,
        }


def save_scripts_and_version(run: Path) -> None:
    scripts = run / "scripts"
    scripts.mkdir(exist_ok=True)
    copied = []
    for name in ("run_serving_followup.py", "kaggle_serving_followup.py", "modal_serving_followup.py"):
        src = HERE / name
        if src.is_file():
            shutil.copy2(src, scripts / name)
            copied.append({"file": "scripts/" + name, "sha256": sha256(scripts / name)})
    stamp = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "model_name": MODEL_ID,
        "scripts": copied,
        "note": "Version stamp is the timestamp plus the model name. This folder is not a git repository.",
    }
    write_json(run / "raw" / "version_stamp.json", stamp)


def make_graphs_from_saved(run: Path) -> None:
    summary = json.loads((run / "results" / "results.json").read_text())
    exit_rows = []
    csv_path = run / "raw" / "exit_depths_per_token.csv"
    with csv_path.open(newline="") as f:
        exit_rows = list(csv.DictReader(f))
    (run / "graphs").mkdir(exist_ok=True)
    make_graphs(run, summary, exit_rows)


def run_rank0(args, rank: int, world: int, device: str):
    log = []

    def note(msg: str):
        log.append(msg)
        print(msg, flush=True)

    run = make_run_dir(args.out, args.mode)
    note("RUN_DIR=" + str(run))
    label = "LOCAL CPU PRACTICE - NOT GPU SERVING" if not str(device).startswith("cuda") else "GPU SERVING RUN"
    ep = None
    try:
        weights = Path(args.weights)
        if not weights.is_file():
            raise FileNotFoundError("checkpoint not found: " + str(weights))
        model, cfg, info = build_model(device, weights)
        if info["weights_sha256"] != EXPECTED_WEIGHTS_SHA:
            raise RuntimeError("checkpoint sha256 does not match the known real checkpoint")
        if info["missing_keys"] or info["unexpected_keys"]:
            raise RuntimeError("checkpoint keys did not match exactly")
        prompt_ids, tok = tokenize(PROMPTS)
        ep = ExpertParallel(model, rank, world, device)
        note("world=" + str(world) + " device=" + str(device) + " local_experts_rank0=" + str(ep.local_experts))

        write_json(run / "raw" / "prompts.json", {"prompts": PROMPTS, "prompt_token_ids": prompt_ids})
        note("prompt_token_counts=" + str([len(ids) for ids in prompt_ids]))
        correctness = []
        for pi, ids in enumerate(prompt_ids):
            native_logits, native_exit = native_logits_and_exits(model, ids, device)
            dense_logits, dense_exit = ep_full_forward(ep, model, ids, device, skip_exited=False)
            skip_logits, skip_exit = ep_full_forward(ep, model, ids, device, skip_exited=True)
            note(
                "correctness_shapes prompt=" + str(pi)
                + " tokens=" + str(len(ids))
                + " native=" + str(tuple(native_logits.shape))
                + " dense=" + str(tuple(dense_logits.shape))
                + " skip=" + str(tuple(skip_logits.shape))
                + " native_exit=" + str(tuple(native_exit.shape))
            )
            correctness.append({
                "prompt_index": pi,
                "tokens": len(ids),
                "native_exit_iteration": native_exit[0].tolist(),
                "ep_dense_exit_iteration": dense_exit[0].tolist(),
                "ep_skip_exit_iteration": skip_exit[0].tolist(),
                "exit_match_dense": native_exit.tolist() == dense_exit.tolist(),
                "exit_match_skip": native_exit.tolist() == skip_exit.tolist(),
                "max_abs_logit_diff_ep_dense_vs_native": float((dense_logits - native_logits).abs().max()),
                "max_abs_logit_diff_ep_skip_vs_native": float((skip_logits - native_logits).abs().max()),
                "greedy_last_native": int(native_logits[0, -1].argmax()),
                "greedy_last_ep_dense": int(dense_logits[0, -1].argmax()),
                "greedy_last_ep_skip": int(skip_logits[0, -1].argmax()),
            })
        write_json(run / "raw" / "correctness_vs_native.json", correctness)
        note("correctness written")

        warm = serve_policy(ep, model, tok, prompt_ids[:1], device, "fscpq", 1, 1, 1)
        note("warmup generated_tokens=" + str(warm["generated_tokens"]))

        policy_summaries = []
        all_exit = []
        all_steps = []
        generated_all = {}
        power = PowerSampler()
        power.start()
        for policy in POLICIES:
            power.policy = policy
            if str(device).startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            sync(device)
            t0 = time.perf_counter()
            result = serve_policy(
                ep, model, tok, prompt_ids, device, policy,
                args.max_new_tokens, args.max_slots, args.repeats,
            )
            sync(device)
            elapsed = time.perf_counter() - t0
            tok_s = result["generated_tokens"] / elapsed if elapsed > 0 else None
            depths = [r["exit_depth"] for r in result["exit_rows"]]
            item = {
                "policy": policy,
                "generated_tokens": result["generated_tokens"],
                "requests": result["requests"],
                "elapsed_s": elapsed,
                "tok_per_s": tok_s,
                "steps": result["steps"],
                "starvation_steps": result["starvation_steps"],
                "loop_passes_computed": result["loop_passes_computed"],
                "exit_depth_counts": {str(d): depths.count(d) for d in sorted(set(depths))},
                "mean_exit_depth": (sum(depths) / len(depths)) if depths else None,
                "peak_rss_mb": rss_mb(),
                "peak_gpu_mem_mb": gpu_mem_mb(),
                "dispatch_calls_total_so_far": ep.dispatch_calls,
                "dispatch_bytes_sent_total_so_far": ep.bytes_sent,
                "dispatch_bytes_recv_total_so_far": ep.bytes_recv,
            }
            policy_summaries.append(item)
            all_exit.extend(result["exit_rows"])
            all_steps.extend(result["step_rows"])
            generated_all[policy] = result["generated"]
            note("policy=" + policy + " generated=" + str(result["generated_tokens"]) + " elapsed_s=" + str(round(elapsed, 4)) + " tok_per_s=" + str(tok_s))

        write_csv(run / "raw" / "exit_depths_per_token.csv", all_exit)
        write_csv(run / "raw" / "scheduler_steps.csv", all_steps)
        write_json(run / "raw" / "generated_tokens.json", generated_all)
        write_json(run / "raw" / "prompts.json", {"prompts": PROMPTS, "prompt_token_ids": prompt_ids})
        write_json(run / "raw" / "model_load_info.json", info)
        names = []
        if torch.cuda.is_available():
            names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        env = {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "cuda_device_names": names,
            "world_size": world,
            "device": device,
            "time_local": dt.datetime.now().isoformat(timespec="seconds"),
        }
        write_json(run / "raw" / "environment.json", env)
        write_json(run / "raw" / "expert_dispatch.json", {
            "world_size": world,
            "dispatch_calls": ep.dispatch_calls,
            "tokens_dispatched": ep.tokens_dispatched,
            "bytes_sent_from_rank0": ep.bytes_sent,
            "bytes_recv_on_rank0": ep.bytes_recv,
            "note": "Rank 0 broadcasts token rows to expert-owner ranks and receives owned expert outputs.",
        })
        power.stop()
        write_json(run / "raw" / "power_samples.json", power.as_json())
        write_json(run / "raw" / "memory.json", {
            "peak_rss_mb_rank0": rss_mb(),
            "peak_gpu_mem_mb": gpu_mem_mb(),
            "by_policy": [
                {"policy": p["policy"], "peak_rss_mb": p["peak_rss_mb"], "peak_gpu_mem_mb": p["peak_gpu_mem_mb"]}
                for p in policy_summaries
            ],
        })
        unit = "GPU tok/s" if str(device).startswith("cuda") else "CPU tok/s (not GPU tok/s)"
        summary = {
            "label": label,
            "mode": args.mode,
            "model_id": MODEL_ID,
            "real_checkpoint": True,
            "gpu_serving_throughput": bool(str(device).startswith("cuda") and world >= 2),
            "expert_parallel_world_size": world,
            "device": device,
            "tok_per_s_unit": unit,
            "max_new_tokens": args.max_new_tokens,
            "max_slots": args.max_slots,
            "repeats": args.repeats,
            "stop_strings": list(STOP_STRINGS),
            "eos_token_id": EOS_TOKEN_ID,
            "warmup": "one prompt, 1 new token, policy fscpq, not included in timed tok/s",
            "exit_gate": "model real capacity router only",
            "priority_note": "Remaining loop depth is not known before the real gate exits, so shorter-remaining priority was not applied.",
            "policies": policy_summaries,
            "correctness": correctness,
        }
        write_json(run / "results" / "results.json", summary)
        lines = [label, "device=" + str(device), "world_size=" + str(world), "unit=" + unit, ""]
        for p in policy_summaries:
            lines.append(
                p["policy"] + ": tok/s=" + str(p["tok_per_s"]) + " generated=" + str(p["generated_tokens"])
                + " elapsed_s=" + str(p["elapsed_s"]) + " steps=" + str(p["steps"])
                + " starvation=" + str(p["starvation_steps"]) + " mean_exit_depth=" + str(p["mean_exit_depth"])
            )
        lines.append("")
        for c in correctness:
            lines.append(
                "prompt " + str(c["prompt_index"])
                + ": exit_match_dense=" + str(c["exit_match_dense"])
                + " exit_match_skip=" + str(c["exit_match_skip"])
                + " dense_diff=" + str(c["max_abs_logit_diff_ep_dense_vs_native"])
                + " skip_diff=" + str(c["max_abs_logit_diff_ep_skip_vs_native"])
            )
        write_text(run / "results" / "summary.txt", "\n".join(lines) + "\n")
        save_scripts_and_version(run)
        write_json(run / "results" / "run_status.json", {"ok": True, "label": label, "finished": True, "charts_written": False})
        write_text(run / "run_log.txt", "\n".join(log) + "\n")
        ep.stop_workers()
        write_manifest(run, label)
        check = check_manifest(run)
        write_json(run / "results" / "manifest_check.json", check)
        write_manifest(run, label)
        check = check_manifest(run)
        print("MANIFEST_OK=" + str(check["ok"]) + " checked=" + str(check["checked"]) + " bad=" + str(check["bad"]), flush=True)
        print("SAVED_RUN=" + str(run), flush=True)
        return 0 if check["ok"] else 1
    except Exception:
        err = traceback.format_exc()
        write_text(run / "error.txt", err)
        write_text(run / "run_log.txt", "\n".join(log) + "\n" + err)
        write_json(run / "results" / "run_status.json", {"ok": False, "finished": False})
        print(err, flush=True)
        if ep is not None:
            try:
                ep.stop_workers()
            except Exception:
                pass
        return 1


def spawn_worker(rank, world, device, weights, port):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    backend = "nccl" if str(device).startswith("cuda") else "gloo"
    dist.init_process_group(backend, rank=rank, world_size=world)
    try:
        rank_device = device if not str(device).startswith("cuda") else ("cuda:" + str(rank))
        model, cfg, info = build_model(rank_device, Path(weights))
        ep = ExpertParallel(model, rank, world, rank_device)
        ep.worker_loop()
    finally:
        dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--charts-from", default=None, help="Write charts from an already saved run folder. Does not rerun the model.")
    ap.add_argument("--mode", default="practice", choices=("practice", "real"))
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--world-size", type=int, default=2)
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=2)
    ap.add_argument("--max-slots", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--port", type=int, default=29571)
    args = ap.parse_args()
    if args.charts_from:
        make_graphs_from_saved(Path(args.charts_from))
        print("CHARTS_WRITTEN=" + str(args.charts_from), flush=True)
        return 0

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available. Not run.", flush=True)
        return 2
    world = args.world_size
    if device == "cuda" and torch.cuda.device_count() < world:
        print("Need " + str(world) + " GPUs for expert parallelism, found " + str(torch.cuda.device_count()) + ". Not run.", flush=True)
        return 2

    if world == 1:
        return run_rank0(args, 0, 1, device)

    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    procs = []
    for rank in range(1, world):
        p = ctx.Process(target=spawn_worker, args=(rank, world, device, args.weights, args.port))
        p.start()
        procs.append(p)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(args.port)
    backend = "nccl" if device.startswith("cuda") else "gloo"
    dist.init_process_group(backend, rank=0, world_size=world)
    rank_device = device if not device.startswith("cuda") else "cuda:0"
    code = 1
    try:
        code = run_rank0(args, 0, world, rank_device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    for p in procs:
        p.join(timeout=180)
        if p.exitcode not in (0, None):
            print("worker exit " + str(p.exitcode), flush=True)
            code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
