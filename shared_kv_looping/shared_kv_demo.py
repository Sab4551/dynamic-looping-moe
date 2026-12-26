#!/usr/bin/env python3
"""Self-contained Loop-Shared KV proof-of-concept.

Runs on CPU or CUDA with no external downloads. Compares Ouro-style per-loop
KV slots against a single shared KV slot per layer written at each token's
exit step.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn


@dataclass(frozen=True)
class TinyLoopConfig:
    vocab_size: int = 128
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    k_max: int = 4
    seed: int = 42

    @property
    def head_dim(self) -> int:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        return self.d_model // self.n_heads


def default_exit_depths(seq_len: int, k_max: int) -> list[int]:
    """Deterministic mixed depths in {1, ..., k_max} with some early exits."""
    depths = []
    for i in range(seq_len):
        # Mix early and late exits so skip, copy, and full paths all fire.
        depths.append(1 + ((i * 3 + 1) % k_max))
    return depths


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return self.weight * (x / rms)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TinyLoopConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def project_qkv(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [d_model] for one decode token
        q = self.q_proj(x).view(self.n_heads, self.head_dim)
        k = self.k_proj(x).view(self.n_heads, self.head_dim)
        v = self.v_proj(x).view(self.n_heads, self.head_dim)
        return q, k, v

    def attend(
        self,
        q: torch.Tensor,
        k_cur: torch.Tensor,
        v_cur: torch.Tensor,
        past_k: torch.Tensor | None,
        past_v: torch.Tensor | None,
    ) -> torch.Tensor:
        if past_k is None:
            k = k_cur.unsqueeze(1)
            v = v_cur.unsqueeze(1)
        else:
            k = torch.cat([past_k, k_cur.unsqueeze(1)], dim=1)
            v = torch.cat([past_v, v_cur.unsqueeze(1)], dim=1)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q.unsqueeze(1), k.transpose(-1, -2)) * scale
        weights = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(weights, v).squeeze(1)
        return self.o_proj(ctx.reshape(-1))


class LoopBlock(nn.Module):
    def __init__(self, cfg: TinyLoopConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ff_norm = RMSNorm(cfg.d_model)
        self.ff = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.d_ff, cfg.d_model, bias=False),
        )

    def forward_decode(
        self,
        x: torch.Tensor,
        past_k: torch.Tensor | None,
        past_v: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = self.attn.project_qkv(self.attn_norm(x))
        h = x + self.attn.attend(q, k, v, past_k, past_v)
        h = h + self.ff(self.ff_norm(h))
        return h, k, v


class _LoopedBackbone(nn.Module):
    def __init__(self, cfg: TinyLoopConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(LoopBlock(cfg) for _ in range(cfg.n_layers))
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def logits_from_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.final_norm(hidden))


def _empty_layer_cache(cfg: TinyLoopConfig, device: torch.device) -> list[dict[str, torch.Tensor | None]]:
    return [{"k": None, "v": None} for _ in range(cfg.n_layers)]


def _append_kv(
    slot: dict[str, torch.Tensor | None], k: torch.Tensor, v: torch.Tensor
) -> None:
    k_row = k.unsqueeze(1)
    v_row = v.unsqueeze(1)
    if slot["k"] is None:
        slot["k"] = k_row
        slot["v"] = v_row
    else:
        slot["k"] = torch.cat([slot["k"], k_row], dim=1)
        slot["v"] = torch.cat([slot["v"], v_row], dim=1)


def _cache_seq_len(slot: dict[str, torch.Tensor | None]) -> int:
    if slot["k"] is None:
        return 0
    return int(slot["k"].shape[1])


def kv_cache_nbytes(cache: object) -> int:
    total = 0
    if isinstance(cache, list):
        for item in cache:
            total += kv_cache_nbytes(item)
        return total
    if isinstance(cache, dict):
        for value in cache.values():
            total += kv_cache_nbytes(value)
        return total
    if torch.is_tensor(cache):
        return int(cache.numel() * cache.element_size())
    return 0


class PerLoopKVLoopedTransformer(_LoopedBackbone):
    """Ouro-style cache: K_max independent KV slots per layer."""

    def init_cache(self, device: torch.device) -> list[list[dict[str, torch.Tensor | None]]]:
        return [_empty_layer_cache(self.cfg, device) for _ in range(self.cfg.k_max)]

    def slot_lengths(
        self, cache: list[list[dict[str, torch.Tensor | None]]]
    ) -> list[list[int]]:
        return [[_cache_seq_len(slot) for slot in loop] for loop in cache]

    def decode_token(
        self,
        token_id: int,
        cache: list[list[dict[str, torch.Tensor | None]]],
        exit_depth: int,
        mode: str,
    ) -> tuple[torch.Tensor, int]:
        """Decode one token.

        mode:
          - ``full``: run all K_max loops and write every slot.
          - ``naive_skip``: stop at exit_depth and leave deeper slots unwritten.
          - ``copy_exit``: stop at exit_depth, then copy exit-step KV into deeper slots.
        """
        if mode not in {"full", "naive_skip", "copy_exit"}:
            raise ValueError(f"unknown per-loop mode: {mode}")
        if not 1 <= exit_depth <= self.cfg.k_max:
            raise ValueError("exit_depth must be in 1..k_max")

        device = self.embed.weight.device
        hidden = self.embed(torch.tensor(token_id, device=device))
        steps = self.cfg.k_max if mode == "full" else exit_depth
        exit_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        loops_run = 0

        for ut in range(steps):
            next_hidden = hidden
            layer_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
            for layer_idx, layer in enumerate(self.layers):
                slot = cache[ut][layer_idx]
                next_hidden, k, v = layer.forward_decode(next_hidden, slot["k"], slot["v"])
                _append_kv(slot, k, v)
                layer_kv.append((k, v))
            hidden = next_hidden
            loops_run += 1
            if ut + 1 == exit_depth:
                exit_kv = layer_kv
                exit_hidden = hidden

        if mode == "full":
            # Match Ouro: execute every loop, then select the exit-step hidden state.
            # Recompute the exit hidden by replaying is unnecessary: we saved it.
            logits = self.logits_from_hidden(exit_hidden)
            return logits, loops_run

        if mode == "copy_exit":
            for ut in range(exit_depth, self.cfg.k_max):
                for layer_idx, (k, v) in enumerate(exit_kv):
                    _append_kv(cache[ut][layer_idx], k, v)

        logits = self.logits_from_hidden(exit_hidden)
        return logits, loops_run


class SharedKVLoopedTransformer(_LoopedBackbone):
    """One shared KV slot per layer, written once at the token exit step."""

    def init_cache(self, device: torch.device) -> list[dict[str, torch.Tensor | None]]:
        return _empty_layer_cache(self.cfg, device)

    def slot_lengths(self, cache: list[dict[str, torch.Tensor | None]]) -> list[int]:
        return [_cache_seq_len(slot) for slot in cache]

    def decode_token(
        self,
        token_id: int,
        cache: list[dict[str, torch.Tensor | None]],
        exit_depth: int,
        skip_unused: bool,
    ) -> tuple[torch.Tensor, int]:
        if not 1 <= exit_depth <= self.cfg.k_max:
            raise ValueError("exit_depth must be in 1..k_max")

        device = self.embed.weight.device
        hidden = self.embed(torch.tensor(token_id, device=device))
        steps = exit_depth if skip_unused else self.cfg.k_max
        exit_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        exit_hidden = hidden
        loops_run = 0

        for ut in range(steps):
            next_hidden = hidden
            layer_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
            for layer_idx, layer in enumerate(self.layers):
                slot = cache[layer_idx]
                # Past tokens are read from the shared slot. The current token's
                # K/V for this loop are used only for this step's attention.
                next_hidden, k, v = layer.forward_decode(next_hidden, slot["k"], slot["v"])
                layer_kv.append((k, v))
            hidden = next_hidden
            loops_run += 1
            if ut + 1 == exit_depth:
                exit_kv = layer_kv
                exit_hidden = hidden

        for layer_idx, (k, v) in enumerate(exit_kv):
            _append_kv(cache[layer_idx], k, v)

        logits = self.logits_from_hidden(exit_hidden)
        return logits, loops_run


def _clone_module_weights(src: nn.Module, dst: nn.Module) -> None:
    dst.load_state_dict(src.state_dict())


def build_models(
    cfg: TinyLoopConfig, device: torch.device
) -> tuple[PerLoopKVLoopedTransformer, SharedKVLoopedTransformer]:
    torch.manual_seed(cfg.seed)
    per_loop = PerLoopKVLoopedTransformer(cfg).to(device)
    shared = SharedKVLoopedTransformer(cfg).to(device)
    _clone_module_weights(per_loop, shared)
    per_loop.eval()
    shared.eval()
    return per_loop, shared


@torch.inference_mode()
def decode_sequence_per_loop(
    model: PerLoopKVLoopedTransformer,
    tokens: torch.Tensor,
    depths: list[int],
    mode: str,
) -> dict[str, object]:
    cache = model.init_cache(tokens.device)
    logits = []
    loops = 0
    for token_id, depth in zip(tokens.tolist(), depths):
        step_logits, step_loops = model.decode_token(int(token_id), cache, int(depth), mode)
        logits.append(step_logits)
        loops += step_loops
    stacked = torch.stack(logits, dim=0)
    return {
        "logits": stacked,
        "tokens": stacked.argmax(dim=-1),
        "loops": loops,
        "cache": cache,
        "slot_lengths": model.slot_lengths(cache),
        "kv_bytes": kv_cache_nbytes(cache),
    }


@torch.inference_mode()
def decode_sequence_shared(
    model: SharedKVLoopedTransformer,
    tokens: torch.Tensor,
    depths: list[int],
    skip_unused: bool,
) -> dict[str, object]:
    cache = model.init_cache(tokens.device)
    logits = []
    loops = 0
    for token_id, depth in zip(tokens.tolist(), depths):
        step_logits, step_loops = model.decode_token(
            int(token_id), cache, int(depth), skip_unused=skip_unused
        )
        logits.append(step_logits)
        loops += step_loops
    stacked = torch.stack(logits, dim=0)
    return {
        "logits": stacked,
        "tokens": stacked.argmax(dim=-1),
        "loops": loops,
        "cache": cache,
        "slot_lengths": model.slot_lengths(cache),
        "kv_bytes": kv_cache_nbytes(cache),
    }


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max().item())


def _time_decode(fn, warmup: int = 2, trials: int = 5) -> float:
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    samples = []
    for _ in range(trials):
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        samples.append(time.perf_counter() - t0)
    samples.sort()
    return samples[len(samples) // 2]


def run_demo(
    seq_len: int = 32,
    device: str | None = None,
    seed: int = 42,
) -> dict[str, float | int | bool | list]:
    cfg = TinyLoopConfig(seed=seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_device = torch.device(device)
    if torch_device.type == "cpu":
        # Tiny decode graphs are faster and more stable on one CPU thread.
        torch.set_num_threads(1)
    torch.manual_seed(seed)

    per_loop, shared = build_models(cfg, torch_device)
    tokens = torch.randint(0, cfg.vocab_size, (seq_len,), device=torch_device)
    depths = default_exit_depths(seq_len, cfg.k_max)

    full = decode_sequence_per_loop(per_loop, tokens, depths, "full")
    naive = decode_sequence_per_loop(per_loop, tokens, depths, "naive_skip")
    copied = decode_sequence_per_loop(per_loop, tokens, depths, "copy_exit")
    shared_full = decode_sequence_shared(shared, tokens, depths, skip_unused=False)
    shared_skip = decode_sequence_shared(shared, tokens, depths, skip_unused=True)

    naive_lengths = naive["slot_lengths"]
    length_mismatch = any(len(set(layer_lens)) > 1 for layer_lens in zip(*naive_lengths))
    copy_drift = max_abs_diff(full["logits"], copied["logits"])
    shared_drift = max_abs_diff(shared_full["logits"], shared_skip["logits"])
    token_match = bool(torch.equal(shared_full["tokens"], shared_skip["tokens"]))
    kv_ratio = float(full["kv_bytes"]) / float(shared_skip["kv_bytes"])
    flop_ratio = float(shared_full["loops"]) / float(shared_skip["loops"])

    def run_shared_full() -> None:
        decode_sequence_shared(shared, tokens, depths, skip_unused=False)

    def run_shared_skip() -> None:
        decode_sequence_shared(shared, tokens, depths, skip_unused=True)

    full_s = _time_decode(run_shared_full, warmup=2, trials=5)
    skip_s = _time_decode(run_shared_skip, warmup=2, trials=5)
    speedup = full_s / skip_s if skip_s > 0 else float("inf")

    report = {
        "device": str(torch_device),
        "seq_len": seq_len,
        "k_max": cfg.k_max,
        "n_layers": cfg.n_layers,
        "mean_exit_depth": sum(depths) / len(depths),
        "per_loop_naive_length_mismatch": bool(length_mismatch),
        "per_loop_naive_slot_lengths": naive_lengths,
        "per_loop_copy_max_logit_drift": copy_drift,
        "shared_skip_max_logit_drift": shared_drift,
        "shared_skip_token_match": token_match,
        "per_loop_kv_bytes": int(full["kv_bytes"]),
        "shared_kv_bytes": int(shared_skip["kv_bytes"]),
        "kv_memory_reduction": kv_ratio,
        "full_loops": int(shared_full["loops"]),
        "skip_loops": int(shared_skip["loops"]),
        "flop_step_reduction": flop_ratio,
        "shared_full_decode_s": full_s,
        "shared_skip_decode_s": skip_s,
        "wall_clock_speedup": speedup,
    }
    return report


def _print_report(report: dict[str, float | int | bool | list]) -> None:
    print("Loop-Shared KV proof-of-concept")
    print(f"  device: {report['device']}")
    print(f"  seq_len={report['seq_len']}  k_max={report['k_max']}  layers={report['n_layers']}")
    print(f"  mean exit depth: {report['mean_exit_depth']:.3f}")
    print(
        "  per-loop naive skip length mismatch: "
        f"{report['per_loop_naive_length_mismatch']}"
    )
    print(
        "  per-loop exit-step copy max logit drift: "
        f"{report['per_loop_copy_max_logit_drift']:.6e}"
    )
    print(
        "  shared-KV skip max logit drift: "
        f"{report['shared_skip_max_logit_drift']:.4f}"
    )
    print(f"  shared-KV skip token match: {report['shared_skip_token_match']}")
    print(
        "  KV-cache memory: "
        f"{report['per_loop_kv_bytes']} B per-loop vs "
        f"{report['shared_kv_bytes']} B shared "
        f"({report['kv_memory_reduction']:.1f}x)"
    )
    print(
        "  loop steps: "
        f"{report['full_loops']} full vs {report['skip_loops']} skip "
        f"({report['flop_step_reduction']:.3f}x fewer)"
    )
    print(
        "  wall-clock decode: "
        f"{report['shared_full_decode_s']*1e3:.3f} ms full vs "
        f"{report['shared_skip_decode_s']*1e3:.3f} ms skip "
        f"({report['wall_clock_speedup']:.3f}x)"
    )


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = run_demo(seq_len=args.seq_len, device=args.device, seed=args.seed)
    _print_report(report)


if __name__ == "__main__":
    main()
