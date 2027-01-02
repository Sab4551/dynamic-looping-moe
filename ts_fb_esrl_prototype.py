#!/usr/bin/env python3
"""
TS-FB-ESRL proof-of-concept on ByteDance/Ouro-2.6B (frozen backbone), Kaggle Tesla T4, FP16.

Paper mapping (trillion-scale-dynamic-looping-moe.tex, sec:esrl,
"Untested Proposal B: Two-Stage Frozen-Backbone Exit-Switch RL (TS-FB-ESRL)"):

  Paper Stage 1  (Fixed-Depth Backbone RL, then freeze theta_core)
        -> here: the released, already-trained Ouro-2.6B is used as theta_core and frozen
           completely (requires_grad=False). Backbone RL is NOT run (out of reach on one T4).
  Paper Stage 2A (Cached-Trace Warmstart)
        -> here: "Stage 1". One deterministic K_max-pass forward trace per TRAIN problem
           (prompt + gold GSM8K solution, teacher forced) caches {h_t^(k)}, k=1..K_max.
           The tiny Markovian exit head pi_phi(a_t^(k) | h_t^(k)) is warmstarted with
           supervised binary cross-entropy against oracle earliest-agreement loop labels.
  Paper Stage 2B (On-Policy KV-Coupled Exit RL with Frozen Backbone)
        -> here: "Stage 2". Live on-policy rollouts (early exit really skips loop steps and
           the exited step's KV is carried forward, so later tokens read the KV written by
           the exit policy). Objective eq:esrl_obj:
               J(phi) = E[ R_verif(y) - (lambda/|y|) * sum_t k_t ]
           optimized with the GRPO clipped surrogate eq:esrl_pg over stochastic halting
           decisions k in {1..min(k_t, K_max-1)}, group-normalized trajectory advantage,
           plus a KL penalty to the Stage-1 policy (anti-collapse).

Evaluation: held-out GSM8K test problems 0..99 (2-shot CoT, greedy), same set for
  Static K_max=4, Ouro pretrained gate tau=0.5, Ouro pretrained gate tau=0.7,
  Stage-1 head, Stage-2 head for each lambda.
Gate 4 kill criterion (paper tab:gates): kill Stage 2B RL if post-hoc calibrated confidence
  matches learned exit RL within 10% compute; pass if >= 10% lower mean k at iso-accuracy.

No fabricated numbers and no silent fallbacks: missing CUDA, a failed model load, or a
failed correctness check raises immediately.
"""
import os, sys, gc, re, json, math, time, random, hashlib, platform, subprocess, threading
import importlib
import importlib.metadata as md

# ----------------------------------------------------------------------------- config
MODEL_ID = "ByteDance/Ouro-2.6B"
SEED = 42
N_TRAIN = 160                 # GSM8K train problems (Stage 1 traces + Stage 2 rollouts), seeded sample
N_TEST = 100                  # GSM8K test problems, indices 0..99 (same as the paper's B200 run)
MAX_NEW_TOKENS = 256
LAMBDAS = [0.10, 0.25]        # compute-penalty settings for the Pareto sweep
GROUP_SIZE = 4                # G rollouts per prompt (GRPO group)
PROMPTS_PER_ITER = 8          # prompts per Stage-2 iteration  -> 32 rollouts per iteration
STAGE2_ITERS = 4              # on-policy iterations per lambda
PPO_EPOCHS = 2
CLIP_EPS = 0.2
KL_BETA = 0.02                # KL(pi_phi || pi_stage1) penalty
STAGE1_EPOCHS = 6
STAGE1_LR = 1e-3
STAGE2_LR = 3e-4
HEAD_HIDDEN = 512
LOOP_EMB = 16
EVAL_EXIT_THRESHOLD = 0.5     # deterministic eval: exit at step k<K_max if p_exit >= 0.5
ORACLE_STABLE = True          # k* = earliest k with argmax_j == argmax_K for all j >= k
POWER_INTERVAL_S = 0.05

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath(".")
RESULTS_PATH = os.path.join(OUT_DIR, "ts_fb_esrl_results.json")
CHART_PATH = os.path.join(OUT_DIR, "ts_fb_esrl_chart.png")
T_START = time.perf_counter()


def log(*a):
    el = time.perf_counter() - T_START
    print(f"[{int(el // 60):02d}:{el % 60:04.1f}]", *a, flush=True)


def _ver(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def _vt(v):
    return tuple(int(x) for x in v.split(".")[:3] if x.isdigit())


def ensure_packages():
    # Ouro's README: "Please use transformers<4.56.0".
    need = []
    tv = _ver("transformers")
    if tv is None or not (_vt("4.54.0") <= _vt(tv) < _vt("4.56.0")):
        need.append("transformers==4.55.4")
    hv = _ver("huggingface_hub")
    if hv is None or _vt(hv) >= _vt("1.0.0"):
        need.append("huggingface_hub>=0.34.0,<1.0")
    for pkg, mod in [("accelerate", "accelerate"), ("safetensors", "safetensors"), ("matplotlib", "matplotlib"),
                     ("datasets", "datasets"), ("numpy", "numpy"), ("nvidia-ml-py", "pynvml")]:
        if _ver(pkg) is None and _ver(mod) is None:
            need.append(pkg)
    if need:
        log("Installing:", need)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *need])
        importlib.invalidate_caches()


ensure_packages()

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers

if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU found. Use a GPU runtime (Colab: Runtime > Change runtime type > T4 GPU).")
DEVICE = torch.device("cuda:0")
torch.backends.cuda.matmul.allow_tf32 = False
GPU_NAME = torch.cuda.get_device_properties(0).name
TOTAL_VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
log(f"GPU: {GPU_NAME} | VRAM {TOTAL_VRAM_GB:.2f} GB | torch {torch.__version__} | transformers {transformers.__version__}")
if "T4" not in GPU_NAME:
    log(f"WARNING: GPU is {GPU_NAME}, not a Tesla T4. The run continues; timings/power are for this GPU.")

# ----------------------------------------------------------------------------- NVML power
POWER_OK = False
nvml_h = None
POWER_LIMIT_W = None
try:
    import pynvml
    pynvml.nvmlInit()
    nvml_h = pynvml.nvmlDeviceGetHandleByIndex(0)
    POWER_LIMIT_W = pynvml.nvmlDeviceGetPowerManagementLimit(nvml_h) / 1000.0
    pynvml.nvmlDeviceGetPowerUsage(nvml_h)
    POWER_OK = True
except Exception as e:  # power is reported as unavailable, never invented
    log(f"NVML power readings unavailable ({type(e).__name__}: {e}); power/energy will be reported as null.")


class PowerSampler:
    """Background thread sampling NVML power at 20 Hz."""
    def __init__(self, interval_s=POWER_INTERVAL_S):
        self.interval_s = interval_s
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            try:
                self.samples.append(pynvml.nvmlDeviceGetPowerUsage(nvml_h) / 1000.0)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self):
        torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        self.samples = []
        self._stop.clear()
        if POWER_OK:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *a):
        torch.cuda.synchronize()
        self.t1 = time.perf_counter()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def summary(self):
        dur = self.t1 - self.t0
        if not self.samples:
            return {"duration_s": round(dur, 3), "power_available": False, "n_power_samples": 0,
                    "mean_power_w": None, "peak_power_w": None, "energy_joules": None}
        mean_w = float(np.mean(self.samples))
        return {"duration_s": round(dur, 3), "power_available": True, "n_power_samples": len(self.samples),
                "mean_power_w": round(mean_w, 2), "peak_power_w": round(float(np.max(self.samples)), 2),
                "energy_joules": round(mean_w * dur, 2)}


# ----------------------------------------------------------------------------- model (same loading as the working T4/B200 runs)
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache


def _add_cache_setter(name):
    # transformers 4.54-4.55: Cache.key_cache is a read-only property; Ouro's cache assigns to it.
    prop = Cache.__dict__.get(name)
    if isinstance(prop, property) and prop.fset is None:
        store = "_ut_store_" + name

        def fget(self):
            if store in self.__dict__:
                return self.__dict__[store]
            return prop.fget(self)

        def fset(self, value):
            self.__dict__[store] = value
        setattr(Cache, name, property(fget, fset))


_add_cache_setter("key_cache")
_add_cache_setter("value_cache")


def patch_universal_cache(model):
    mod = sys.modules[type(model.model).__module__]
    utc = mod.UniversalTransformerCache
    if "get_mask_sizes" not in utc.__dict__:
        def get_mask_sizes(self, cache_position, layer_idx=0):
            past = self.get_seq_length(layer_idx) if layer_idx < len(self.key_cache) else 0
            return cache_position.shape[0] + past, 0
        utc.get_mask_sizes = get_mask_sizes
    return utc


random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

log(f"Loading {MODEL_ID} in FP16 ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, trust_remote_code=True, torch_dtype=torch.float16, attn_implementation="sdpa",
    device_map={"": 0},
)
model.eval()
UTC = patch_universal_cache(model)
base = model.model
for p in model.parameters():
    p.requires_grad_(False)
assert not any(p.requires_grad for p in model.parameters()), "Backbone is not fully frozen"
K_MAX = int(base.total_ut_steps)
N_LAYERS = int(model.config.num_hidden_layers)
N_IDX = K_MAX * N_LAYERS
HIDDEN = int(model.config.hidden_size)
N_KV = int(model.config.num_key_value_heads)
HD = int(model.config.head_dim)
EOS_ID = tokenizer.eos_token_id
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
N_PARAMS = sum(p.numel() for p in model.parameters())
DTYPE = torch.float16
KV_BYTES_PER_TOKEN_ROW = N_IDX * 2 * N_KV * HD * 2
log(f"Loaded {MODEL_ID}: {N_PARAMS:,} params, {N_LAYERS} layers x {K_MAX} loops = {N_IDX} KV slots, "
    f"hidden {HIDDEN}, FP16, backbone frozen | VRAM used {torch.cuda.memory_allocated()/1e9:.2f} GB")
if K_MAX != 4:
    raise RuntimeError(f"Expected K_max=4 for Ouro-2.6B, got {K_MAX}")


def backbone_fingerprint():
    """SHA-256 over every backbone tensor (exact, bit-level) and the global L2 norm."""
    h = hashlib.sha256()
    sq = 0.0
    n = 0
    for name, p in model.named_parameters():
        h.update(name.encode())
        t = p.detach().contiguous().cpu()
        h.update(t.view(torch.uint16).numpy().tobytes() if t.dtype == torch.float16 else t.numpy().tobytes())
        sq += float(t.double().pow(2).sum().item())
        n += t.numel()
    for name, b in model.named_buffers():
        h.update(name.encode())
        t = b.detach().contiguous().cpu()
        if t.dtype in (torch.float16, torch.bfloat16):
            h.update(t.view(torch.uint16).numpy().tobytes())
        elif t.numel():
            h.update(t.numpy().tobytes())
    return {"sha256": h.hexdigest(), "l2_norm": math.sqrt(sq), "n_parameters": n}


log("Computing backbone SHA-256 / L2 fingerprint before training ...")
FP_BEFORE = backbone_fingerprint()
log(f"Backbone before: sha256={FP_BEFORE['sha256'][:16]}... L2={FP_BEFORE['l2_norm']:.6f}")


# ----------------------------------------------------------------------------- data
from datasets import load_dataset

gsm_train = load_dataset("openai/gsm8k", "main", split="train")
gsm_test = load_dataset("openai/gsm8k", "main", split="test")
rng = np.random.RandomState(SEED)
TRAIN_IDS = sorted(rng.choice(len(gsm_train), size=N_TRAIN, replace=False).tolist())
TEST_IDS = list(range(N_TEST))

FEWSHOT = (
    "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
    "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
    "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. "
    "So there must have been 21 - 15 = 6. #### 6\n\n"
    "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
    "Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. #### 5\n\n"
)


def build_prompt(q):
    return FEWSHOT + "Question: " + q.strip() + "\nAnswer:"


_NUM = r"-?\d[\d,]*(?:\.\d+)?"


def _norm_number(s):
    if s is None:
        return None
    s = s.replace(",", "").strip().rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return None
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return repr(v)


def extract_gsm8k_answer(text, is_gold=False):
    if text is None:
        return None
    hits = re.findall(r"####\s*\$?\s*(" + _NUM + ")", text)
    if hits:
        return _norm_number(hits[-1])
    if is_gold:
        return None
    nums = re.findall(_NUM, text)
    return _norm_number(nums[-1]) if nums else None


def stop_strings_hit(text):
    return ("\nQuestion:" in text) or ("\n\nQuestion" in text)


TRAIN = [{"id": i, "prompt": build_prompt(gsm_train[i]["question"]), "gold_raw": gsm_train[i]["answer"]} for i in TRAIN_IDS]
TEST = [{"id": i, "prompt": build_prompt(gsm_test[i]["question"]), "gold_raw": gsm_test[i]["answer"]} for i in TEST_IDS]
for d in TRAIN + TEST:
    d["gold"] = extract_gsm8k_answer(d["gold_raw"], is_gold=True)
    assert d["gold"] is not None
    d["prompt_ids"] = tokenizer(d["prompt"], return_tensors="pt").input_ids[0]
log(f"Data: {len(TRAIN)} GSM8K train problems (seeded sample of {len(gsm_train)}), "
    f"{len(TEST)} GSM8K test problems (indices 0..{N_TEST-1}); prompt tokens "
    f"train max={max(len(d['prompt_ids']) for d in TRAIN)}, test max={max(len(d['prompt_ids']) for d in TEST)}")


# ----------------------------------------------------------------------------- exit policies
class ExitHead(nn.Module):
    """Tiny Markovian exit head pi_phi(exit | h_t^(k), k): LayerNorm -> [h ; loop-embedding] -> MLP -> exit logit."""
    def __init__(self, d=HIDDEN, h=HEAD_HIDDEN, e=LOOP_EMB, k_max=K_MAX):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.loop_emb = nn.Embedding(k_max, e)
        self.fc1 = nn.Linear(d + e, h)
        self.fc2 = nn.Linear(h, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, -2.0)   # start biased towards 'continue' (deep), like Ouro's gate

    def forward(self, h, k_idx):
        # h: [N, d] (any float dtype), k_idx: [N] long in 0..K_max-1
        x = self.norm(h.float())
        x = torch.cat([x, self.loop_emb(k_idx)], dim=-1)
        return self.fc2(F.gelu(self.fc1(x))).squeeze(-1)   # exit logit, fp32


class HeadPolicy:
    """Learned exit switch. Training rollouts sample Bernoulli(p_exit); evaluation exits if p_exit >= threshold."""
    def __init__(self, head, name, sample, threshold=EVAL_EXIT_THRESHOLD, generator=None):
        self.head = head
        self.name = name
        self.sample = sample
        self.threshold = threshold
        self.generator = generator
        self.skip = True

    def reset(self, B):
        pass

    @torch.no_grad()
    def decide(self, hidden, ut, rows):
        # hidden: [n, 1, d] loop-step output for the active rows
        k_idx = torch.full((hidden.shape[0],), ut, device=hidden.device, dtype=torch.long)
        logit = self.head(hidden[:, 0, :], k_idx)
        p = torch.sigmoid(logit)
        if self.sample:
            a = torch.bernoulli(p, generator=self.generator)
            exit_now = a > 0.5
        else:
            exit_now = p >= self.threshold
        return exit_now, p


class OuroGatePolicy:
    """Ouro's pretrained early_exit_gate with its cumulative-exit rule (same as OuroForCausalLM.forward)."""
    def __init__(self, tau):
        self.tau = tau
        self.name = f"ouro_gate_tau{tau}"
        self.skip = True

    def decide_factory(self):
        return _OuroGateState(self.tau)


class _OuroGateState:
    def __init__(self, tau):
        self.tau = tau
        self.skip = True
        self.rem = None

    @torch.no_grad()
    def decide(self, hidden, ut, rows):
        gate = base.early_exit_gate(hidden)[:, 0, 0].float()
        lam = torch.sigmoid(gate)
        if self.rem is None or self.rem.shape[0] != hidden.shape[0] or rows is None:
            pass
        rem = self.rem_rows[rows] if self.rem_rows is not None else torch.ones_like(lam)
        cum = 1.0 - rem * (1.0 - lam)
        new_rem = rem * (1.0 - lam)
        self.rem_rows[rows] = new_rem
        return cum >= self.tau, cum

    def reset(self, B):
        self.rem_rows = torch.ones(B, device=DEVICE)


class StaticPolicy:
    name = "static_k4"
    skip = False

    def decide_factory(self):
        return self

    def reset(self, B):
        pass

    def decide(self, hidden, ut, rows):
        return torch.zeros(hidden.shape[0], device=hidden.device, dtype=torch.bool), None


# ----------------------------------------------------------------------------- batched KV-coupled decoding with true early-exit skipping
class BatchLoopCache:
    """Per-(loop step, layer) KV slots, cache index = ut * N_LAYERS + layer (OuroAttention).
    The forward batch is a subset of rows (the rows still looping at this step)."""
    def __init__(self, B, max_len):
        self.B = B
        self.max_len = max_len
        self.k = [torch.zeros(B, N_KV, max_len, HD, device=DEVICE, dtype=DTYPE) for _ in range(N_IDX)]
        self.v = [torch.zeros(B, N_KV, max_len, HD, device=DEVICE, dtype=DTYPE) for _ in range(N_IDX)]
        self.ok = [torch.zeros(B, N_KV, max_len, HD, device=DEVICE, dtype=DTYPE) for _ in range(N_LAYERS)]
        self.ov = [torch.zeros(B, N_KV, max_len, HD, device=DEVICE, dtype=DTYPE) for _ in range(N_LAYERS)]
        self.rows = None       # original row index of each forward-batch element
        self.pos = None        # write position of each forward-batch element
        self.ut = 0
        self.M = 1

    def set_step(self, rows, pos, ut, M):
        self.rows, self.pos, self.ut, self.M = rows, pos, ut, M

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        layer = layer_idx % N_LAYERS
        slot = self.ut * N_LAYERS + layer
        rows, pos, M = self.rows, self.pos, self.M
        self.k[slot][rows, :, pos, :] = key_states[:, :, 0, :]
        self.v[slot][rows, :, pos, :] = value_states[:, :, 0, :]
        ok = self.ok[layer][: rows.shape[0], :, :M, :]
        ov = self.ov[layer][: rows.shape[0], :, :M, :]
        ok.copy_(self.k[slot][rows, :, :M, :])
        ov.copy_(self.v[slot][rows, :, :M, :])
        return ok, ov

    def get_seq_length(self, layer_idx=0):
        return self.M - 1

    def carry_forward(self, rows, pos, exit_ut):
        """KV carry-forward: copy the exited token's K/V of step exit_ut into steps exit_ut+1..K_max-1."""
        for layer in range(N_LAYERS):
            src = exit_ut * N_LAYERS + layer
            ks = self.k[src][rows, :, pos, :]
            vs = self.v[src][rows, :, pos, :]
            for u2 in range(exit_ut + 1, K_MAX):
                dst = u2 * N_LAYERS + layer
                self.k[dst][rows, :, pos, :] = ks
                self.v[dst][rows, :, pos, :] = vs


@torch.no_grad()
def ut_step_decode(hidden, cache, rows, pos, ut, M):
    pos_ids = pos[:, None]
    pos_emb = base.rotary_emb(hidden, pos_ids)
    ar = torch.arange(M, device=DEVICE)[None, :]
    valid = ar <= pos[:, None]
    mask = torch.zeros((rows.shape[0], 1, 1, M), device=DEVICE, dtype=DTYPE)
    mask.masked_fill_(~valid[:, None, None, :], torch.finfo(DTYPE).min)
    cache.set_step(rows, pos, ut, M)
    for layer in base.layers[:N_LAYERS]:
        hidden = layer(hidden, attention_mask=mask, position_ids=pos_ids, past_key_value=cache, use_cache=True,
                       cache_position=None, position_embeddings=pos_emb, current_ut=ut)
    hidden = base.norm(hidden)
    return hidden


@torch.no_grad()
def prefill_one(ids):
    """Prompt prefill: always all K_max loop steps (exact KV at every step). Returns (first token, cache)."""
    past = UTC(N_IDX)
    S = ids.shape[0]
    cpos = torch.arange(S, device=DEVICE)
    hidden = base.embed_tokens(ids[None].to(DEVICE))
    q = torch.arange(S, device=DEVICE)[:, None]
    kk = torch.arange(S, device=DEVICE)[None, :]
    mask = torch.zeros(S, S, device=DEVICE, dtype=DTYPE).masked_fill(kk > q, torch.finfo(DTYPE).min)[None, None]
    pos_emb = base.rotary_emb(hidden, cpos[None])
    last = None
    for ut in range(K_MAX):
        for layer in base.layers[:N_LAYERS]:
            hidden = layer(hidden, attention_mask=mask, position_ids=cpos[None], past_key_value=past, use_cache=True,
                           cache_position=cpos, position_embeddings=pos_emb, current_ut=ut)
        hidden = base.norm(hidden)
        last = hidden
    logits = model.lm_head(last[:, -1:, :])
    tok = int(logits.float().argmax(dim=-1).item())
    kv = [(past.key_cache[i].clone(), past.value_cache[i].clone()) for i in range(N_IDX)]
    return tok, kv, S


def choose_batch_size(max_len, cap):
    free, _ = torch.cuda.mem_get_info()
    per_row = KV_BYTES_PER_TOKEN_ROW * max_len * 1.0 + N_LAYERS * 2 * N_KV * max_len * HD * 2
    budget = free - 1.6e9   # activations, lm_head logits, fragmentation
    B = int(budget // per_row)
    return max(1, min(cap, B))


@torch.no_grad()
def generate_batch(problems, policy, sample_seed=None, record=False, label="", progress_every=32):
    """Greedy token decoding for a list of problems (each may repeat for grouped rollouts).
    policy: StaticPolicy | OuroGatePolicy | HeadPolicy. Returns per-problem dicts."""
    B = len(problems)
    t0 = time.perf_counter()
    pref = [prefill_one(p["prompt_ids"]) for p in problems]
    max_len = max(s for _, _, s in pref) + MAX_NEW_TOKENS + 2
    cache = BatchLoopCache(B, max_len)
    for r, (_, kv, S) in enumerate(pref):
        for i in range(N_IDX):
            cache.k[i][r, :, :S, :] = kv[i][0][0]
            cache.v[i][r, :, :S, :] = kv[i][1][0]
    pos = torch.tensor([S for _, _, S in pref], device=DEVICE, dtype=torch.long)
    first = [t for t, _, _ in pref]
    del pref
    gen = [[first[r]] for r in range(B)]
    finished = [first[r] == EOS_ID for r in range(B)]
    cur = torch.tensor(first, device=DEVICE, dtype=torch.long)
    depths = [[K_MAX] for _ in range(B)]          # first answer token comes from the full prefill
    computed = [K_MAX * 1 for _ in range(B)]
    traces = [{"h": [], "k": [], "a": [], "p": []} for _ in range(B)] if record else None
    state = policy.decide_factory() if hasattr(policy, "decide_factory") else policy
    g = None
    if isinstance(policy, HeadPolicy) and policy.sample:
        g = torch.Generator(device=DEVICE)
        g.manual_seed(sample_seed if sample_seed is not None else SEED)
        policy.generator = g

    for step in range(1, MAX_NEW_TOKENS):
        active = torch.tensor([not f for f in finished], device=DEVICE, dtype=torch.bool)
        if not bool(active.any()):
            break
        state.reset(B)
        rows_active = torch.nonzero(active, as_tuple=False).flatten()
        M = int(pos[rows_active].max().item()) + 1
        hidden_all = base.embed_tokens(cur[:, None])
        exit_hidden = torch.zeros_like(hidden_all)
        exit_ut = torch.full((B,), K_MAX - 1, device=DEVICE, dtype=torch.long)
        rows = rows_active
        for ut in range(K_MAX):
            if rows.numel() == 0:
                break
            h_in = hidden_all[rows]
            hidden = ut_step_decode(h_in, cache, rows, pos[rows], ut, M)
            hidden_all = hidden_all.clone()
            hidden_all[rows] = hidden
            if ut == K_MAX - 1:
                exit_now = torch.ones(rows.shape[0], device=DEVICE, dtype=torch.bool)
                p_exit = None
            elif not policy.skip:
                exit_now = torch.zeros(rows.shape[0], device=DEVICE, dtype=torch.bool)
                p_exit = None
            else:
                exit_now, p_exit = state.decide(hidden, ut, rows)
            if record and ut < K_MAX - 1 and isinstance(policy, HeadPolicy):
                for j, r in enumerate(rows.tolist()):
                    traces[r]["h"].append(hidden[j, 0, :].to(torch.float16).cpu())
                    traces[r]["k"].append(ut)
                    traces[r]["a"].append(int(exit_now[j].item()))
                    traces[r]["p"].append(float(p_exit[j].item()))
            newly = exit_now
            if newly.any():
                er = rows[newly]
                exit_hidden[er] = hidden[newly]
                exit_ut[er] = ut
                if ut < K_MAX - 1:
                    cache.carry_forward(er, pos[er], ut)
            rows = rows[~newly]
        # depth accounting for active rows
        for r in rows_active.tolist():
            depths[r].append(int(exit_ut[r].item()) + 1)
            computed[r] += int(exit_ut[r].item()) + 1
        logits = model.lm_head(exit_hidden[rows_active]).squeeze(1)
        nxt = logits.float().argmax(dim=-1).tolist()
        for j, r in enumerate(rows_active.tolist()):
            tok = nxt[j]
            gen[r].append(tok)
            pos[r] += 1
            cur[r] = tok
            if tok == EOS_ID:
                finished[r] = True
            elif len(gen[r]) % 8 == 0 and stop_strings_hit(tokenizer.decode(gen[r], skip_special_tokens=True)):
                finished[r] = True
        if progress_every and step % progress_every == 0:
            log(f"    {label} decode step {step}/{MAX_NEW_TOKENS-1} | active {int(active.sum())}/{B} | "
                f"{time.perf_counter()-t0:.0f}s")
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    out = []
    for r in range(B):
        text = tokenizer.decode(gen[r], skip_special_tokens=True)
        text = text.split("\nQuestion:")[0].split("\n\nQuestion")[0]
        pred = extract_gsm8k_answer(text, is_gold=False)
        item = {"text": text, "pred": pred, "gold": problems[r]["gold"],
                "correct": bool(pred is not None and pred == problems[r]["gold"]),
                "n_tokens": len(gen[r]), "depths": depths[r], "computed_loops": computed[r]}
        if record:
            tr = traces[r]
            item["trace"] = {"h": torch.stack(tr["h"]) if tr["h"] else torch.zeros(0, HIDDEN, dtype=torch.float16),
                             "k": tr["k"], "a": tr["a"], "p": tr["p"], "n_tokens": len(gen[r])}
        out.append(item)
    del cache
    return out, dt


def run_policy_on_set(problems, policy, label, batch_cap=16, record=False, sample_seed=None, measure_power=True):
    results = []
    total_time = 0.0
    max_len = max(len(p["prompt_ids"]) for p in problems) + MAX_NEW_TOKENS + 2
    B = choose_batch_size(max_len, batch_cap)
    log(f"  [{label}] {len(problems)} sequences, batch size {B} (max_len {max_len})")
    torch.cuda.reset_peak_memory_stats()
    with PowerSampler() as ps:
        for s in range(0, len(problems), B):
            chunk = problems[s:s + B]
            out, dt = generate_batch(chunk, policy, sample_seed=(None if sample_seed is None else sample_seed + s),
                                     record=record, label=label)
            results.extend(out)
            total_time += dt
            done = len(results)
            acc = 100.0 * sum(r["correct"] for r in results) / done
            log(f"  [{label}] {done}/{len(problems)} done | running acc {acc:.1f}% | batch {dt:.1f}s")
    pstat = ps.summary()
    return results, pstat, torch.cuda.max_memory_allocated() / 1e9


def summarize_eval(results, pstat, peak_vram, name, extra=None):
    n = len(results)
    correct = sum(r["correct"] for r in results)
    all_depths = [d for r in results for d in r["depths"]]
    hist = [sum(1 for d in all_depths if d == k) for k in range(1, K_MAX + 1)]
    toks = sum(r["n_tokens"] for r in results)
    comp = sum(r["computed_loops"] for r in results)
    out = {
        "policy": name,
        "n_problems": n,
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / n, 2),
        "mean_exit_depth": round(float(np.mean(all_depths)), 4),
        "mean_computed_loops_per_token": round(comp / max(len(all_depths), 1), 4),
        "depth_hist_k1_to_k4": hist,
        "generated_tokens": toks,
        "tokens_per_s": round(toks / pstat["duration_s"], 2),
        "peak_vram_gb": round(peak_vram, 2),
        "joules_per_token": (round(pstat["energy_joules"] / toks, 5) if pstat["energy_joules"] is not None and toks else None),
        **pstat,
    }
    if extra:
        out.update(extra)
    return out


# ----------------------------------------------------------------------------- correctness checks
def correctness_checks():
    ids = TEST[0]["prompt_ids"].to(DEVICE)
    res = {}
    with torch.inference_mode():
        ref = model(input_ids=ids[None], use_cache=True)
        tok, kv, S = prefill_one(ids)
        res["prefill_first_token_matches_ouro"] = tok == int(ref.logits[0, -1].float().argmax().item())
        # reference greedy continuation at full depth
        ref_tokens, p, lg = [], ref.past_key_values, ref.logits
        for _ in range(24):
            t = int(lg[0, -1].float().argmax().item())
            ref_tokens.append(t)
            lg = model(input_ids=torch.tensor([[t]], device=DEVICE), past_key_values=p, use_cache=True).logits
    global MAX_NEW_TOKENS
    saved = MAX_NEW_TOKENS
    MAX_NEW_TOKENS = 24
    try:
        out, _ = generate_batch([TEST[0]], StaticPolicy(), label="check-static")
        ref_text = tokenizer.decode(ref_tokens, skip_special_tokens=True).split("\nQuestion:")[0]
        # prefix comparison: our text may hold the 24th token plus nothing more, reference has 24 tokens
        res["static_text_matches_ouro_first24"] = len(out[0]["text"]) >= len(ref_text) and out[0]["text"][:len(ref_text)] == ref_text
        # head that never exits (p_exit ~ 0) with skipping must reproduce static
        head = ExitHead().to(DEVICE)
        with torch.no_grad():
            head.fc2.bias.fill_(-30.0)
        out2, _ = generate_batch([TEST[0]], HeadPolicy(head, "never_exit", sample=False), label="check-neverexit")
        res["never_exit_head_matches_static"] = out2[0]["text"] == out[0]["text"]
        res["never_exit_depth_is_4"] = all(d == K_MAX for d in out2[0]["depths"])
        # head that always exits at k=1: depth 1 on decode tokens, KV slots carried -> must run without error
        with torch.no_grad():
            head.fc2.bias.fill_(30.0)
        out3, _ = generate_batch([TEST[0]], HeadPolicy(head, "always_exit1", sample=False), label="check-exit1")
        res["always_exit1_decode_depth_is_1"] = all(d == 1 for d in out3[0]["depths"][1:])
    finally:
        MAX_NEW_TOKENS = saved
    log("Correctness checks: " + json.dumps(res))
    if not all(res.values()):
        raise RuntimeError("Correctness check failed: " + json.dumps(res))
    return res


# ----------------------------------------------------------------------------- Stage 1 (paper Stage 2A): cached-trace warmstart
@torch.no_grad()
def collect_cached_traces(problems):
    """One deterministic K_max-pass forward trace per problem on prompt + gold solution (teacher forced).
    Caches h_t^(k) and per-loop next-token predictions at every solution-token position."""
    H, PRED, KLK = [], [], []
    t0 = time.perf_counter()
    for n, p in enumerate(problems):
        sol = " " + p["gold_raw"].strip()
        sol_ids = tokenizer(sol, return_tensors="pt", add_special_tokens=False).input_ids[0]
        ids = torch.cat([p["prompt_ids"], sol_ids]).to(DEVICE)
        plen = len(p["prompt_ids"])
        out = base(input_ids=ids[None], use_cache=False)
        hs_list = out[1]
        # positions predicting solution tokens: plen-1 .. len-2
        pos_idx = torch.arange(plen - 1, ids.shape[0] - 1, device=DEVICE)
        hk = torch.stack([hs_list[k][0, pos_idx, :] for k in range(K_MAX)], dim=1)   # [T, K, d]
        preds, logps = [], []
        for k in range(K_MAX):
            lg = model.lm_head(hk[:, k, :]).float()
            preds.append(lg.argmax(dim=-1))
            logps.append(F.log_softmax(lg, dim=-1))
        preds = torch.stack(preds, dim=1)   # [T, K]
        kl = []
        for k in range(K_MAX):
            kl.append((logps[K_MAX - 1].exp() * (logps[K_MAX - 1] - logps[k])).sum(dim=-1))
        H.append(hk.to(torch.float16).cpu())
        PRED.append(preds.cpu())
        KLK.append(torch.stack(kl, dim=1).cpu())
        if (n + 1) % 20 == 0 or n + 1 == len(problems):
            log(f"  [Stage 1 traces] {n+1}/{len(problems)} problems | {time.perf_counter()-t0:.0f}s")
    return torch.cat(H), torch.cat(PRED), torch.cat(KLK)


def oracle_earliest_agreement(preds):
    """k* (1-based): earliest loop k such that the top-1 prediction equals the final loop K_max prediction
    (stable: for all j >= k when ORACLE_STABLE)."""
    T = preds.shape[0]
    agree = preds == preds[:, K_MAX - 1:K_MAX]
    kstar = torch.full((T,), K_MAX, dtype=torch.long)
    if ORACLE_STABLE:
        ok_from = torch.ones(T, dtype=torch.bool)
        for k in range(K_MAX - 1, 0, -1):
            ok_from = ok_from & agree[:, k - 1]
            kstar[ok_from] = k
    else:
        for k in range(K_MAX - 1, 0, -1):
            kstar[agree[:, k - 1]] = k
    return kstar


def stage1_targets(kstar):
    """For decision steps k=1..K_max-1: exit label = 1 if k >= k* (the head should exit at k*)."""
    ks = torch.arange(1, K_MAX, dtype=torch.long)[None, :]
    return (ks >= kstar[:, None]).float()


def train_stage1(head, H, kstar):
    N = H.shape[0]
    K_DEC = K_MAX - 1
    X = H[:, :K_DEC, :].reshape(N * K_DEC, HIDDEN)
    kk = torch.arange(K_DEC)[None, :].expand(N, K_DEC).reshape(-1)
    Y = stage1_targets(kstar).reshape(-1)
    assert X.shape[0] == kk.shape[0] == Y.shape[0], (X.shape, kk.shape, Y.shape)
    opt = torch.optim.AdamW(head.parameters(), lr=STAGE1_LR, weight_decay=0.0)
    bs = 4096
    curve = []
    gcpu = torch.Generator().manual_seed(SEED)
    for ep in range(1, STAGE1_EPOCHS + 1):
        perm = torch.randperm(X.shape[0], generator=gcpu)
        tot, nb, correct = 0.0, 0, 0
        for s in range(0, X.shape[0], bs):
            idx = perm[s:s + bs]
            xb = X[idx].to(DEVICE)
            kb = kk[idx].to(DEVICE)
            yb = Y[idx].to(DEVICE)
            logit = head(xb, kb)
            loss = F.binary_cross_entropy_with_logits(logit, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.item()); nb += 1
            correct += int(((logit > 0).float() == yb).sum().item())
        with torch.no_grad():
            pk = head_exit_depth_on_trace(head, H)
            agree = float((pk == kstar).float().mean().item())
        curve.append({"epoch": ep, "bce_loss": round(tot / nb, 5), "decision_accuracy": round(correct / X.shape[0], 4),
                      "exit_depth_matches_oracle_frac": round(agree, 4), "mean_head_exit_depth": round(float(pk.float().mean()), 4)})
        log(f"  [Stage 1] epoch {ep}/{STAGE1_EPOCHS} | BCE {tot/nb:.4f} | decision acc {correct/X.shape[0]:.3f} | "
            f"depth==oracle {agree:.3f} | mean head depth {float(pk.float().mean()):.3f}")
    return curve


@torch.no_grad()
def head_exit_depth_on_trace(head, H, threshold=EVAL_EXIT_THRESHOLD):
    """Deterministic exit depth of the head on cached traces (no KV coupling: trace-level diagnostic)."""
    N = H.shape[0]
    depth = torch.full((N,), K_MAX, dtype=torch.long)
    done = torch.zeros(N, dtype=torch.bool)
    for k in range(K_MAX - 1):
        logit = head(H[:, k, :].to(DEVICE), torch.full((N,), k, device=DEVICE, dtype=torch.long))
        ex = (torch.sigmoid(logit) >= threshold).cpu() & ~done
        depth[ex] = k + 1
        done |= ex
    return depth


# ----------------------------------------------------------------------------- Stage 2 (paper Stage 2B): on-policy exit RL
def bern_kl(p, q):
    p = p.clamp(1e-6, 1 - 1e-6)
    q = q.clamp(1e-6, 1 - 1e-6)
    return p * (p.log() - q.log()) + (1 - p) * ((1 - p).log() - (1 - q).log())


def bern_entropy(p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(p * p.log() + (1 - p) * (1 - p).log())


def trajectory_logprob(head, ref_head, tr):
    """Per-decision log pi(a|h,k) for stochastic decisions, plus KL to the reference (Stage 1) head."""
    h = tr["h"].to(DEVICE)
    k = torch.tensor(tr["k"], device=DEVICE, dtype=torch.long)
    a = torch.tensor(tr["a"], device=DEVICE, dtype=torch.float32)
    if h.shape[0] == 0:
        z = torch.zeros((), device=DEVICE)
        return z, z, z, 0
    logit = head(h, k)
    p = torch.sigmoid(logit)
    logp = a * F.logsigmoid(logit) + (1 - a) * F.logsigmoid(-logit)
    with torch.no_grad():
        q = torch.sigmoid(ref_head(h, k))
    kl = bern_kl(p, q)
    ent = bern_entropy(p)
    return logp, kl, ent, h.shape[0]


def train_stage2(lam, stage1_state, train_problems):
    head = ExitHead().to(DEVICE)
    head.load_state_dict(stage1_state)
    ref = ExitHead().to(DEVICE)
    ref.load_state_dict(stage1_state)
    for p in ref.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(head.parameters(), lr=STAGE2_LR)
    curve = []
    order = list(range(len(train_problems)))
    rs = random.Random(SEED + int(lam * 1000))
    rs.shuffle(order)
    ptr = 0
    for it in range(1, STAGE2_ITERS + 1):
        if ptr + PROMPTS_PER_ITER > len(order):
            rs.shuffle(order)
            ptr = 0
        pick = order[ptr:ptr + PROMPTS_PER_ITER]
        ptr += PROMPTS_PER_ITER
        batch = []
        groups = []
        for gi, pi in enumerate(pick):
            for _ in range(GROUP_SIZE):
                batch.append(train_problems[pi])
                groups.append(gi)
        log(f"  [Stage 2 lambda={lam}] iter {it}/{STAGE2_ITERS}: sampling {len(batch)} on-policy rollouts "
            f"({len(pick)} prompts x G={GROUP_SIZE})")
        pol = HeadPolicy(head, f"stage2_rollout_lam{lam}", sample=True)
        rolls, _, _ = run_policy_on_set(batch, pol, f"rollout lam={lam} it={it}", batch_cap=GROUP_SIZE * PROMPTS_PER_ITER,
                                        record=True, sample_seed=SEED + 100 * it + int(lam * 1000), measure_power=False)
        # rewards: eq:esrl_obj  R = R_verif(y) - (lambda/|y|) sum_t k_t
        R, corr, kd = [], [], []
        for r in rolls:
            kbar = float(np.mean(r["depths"]))
            R.append((1.0 if r["correct"] else 0.0) - lam * kbar)
            corr.append(1.0 if r["correct"] else 0.0)
            kd.append(kbar)
        R = np.array(R); groups = np.array(groups)
        adv = np.zeros_like(R)
        n_deg = 0
        for gi in range(len(pick)):
            m = groups == gi
            rg = R[m]
            sd = rg.std()
            if sd < 1e-8:
                n_deg += 1
                adv[m] = 0.0
            else:
                adv[m] = (rg - rg.mean()) / (sd + 1e-6)
        adv_t = torch.tensor(adv, device=DEVICE, dtype=torch.float32)
        # old log-probs (behaviour policy == current policy at sampling time)
        with torch.no_grad():
            old = [trajectory_logprob(head, ref, r["trace"])[0].detach() for r in rolls]
        stats = {}
        for epoch in range(1, PPO_EPOCHS + 1):
            opt.zero_grad(set_to_none=True)
            pg_total, kl_total, ent_total, clip_frac, ndec = 0.0, 0.0, 0.0, 0.0, 0
            for i, r in enumerate(rolls):
                logp, kl, ent, n = trajectory_logprob(head, ref, r["trace"])
                if n == 0:
                    continue
                ratio = torch.exp(logp - old[i])
                A = adv_t[i]
                surr = torch.min(ratio * A, torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * A)
                # length normalization by |y| (generated tokens), as in eq:esrl_pg
                Ly = max(r["n_tokens"], 1)
                loss_i = (-surr.sum() + KL_BETA * kl.sum()) / Ly
                (loss_i / len(rolls)).backward()
                pg_total += float(surr.sum().item()) / Ly
                kl_total += float(kl.mean().item())
                ent_total += float(ent.mean().item())
                clip_frac += float(((ratio - 1).abs() > CLIP_EPS).float().mean().item())
                ndec += 1
            gn = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0))
            opt.step()
            stats = {"pg_surrogate": pg_total / max(ndec, 1), "kl_to_stage1": kl_total / max(ndec, 1),
                     "policy_entropy": ent_total / max(ndec, 1), "clip_frac": clip_frac / max(ndec, 1), "grad_norm": gn}
            log(f"    [Stage 2 lambda={lam}] iter {it} epoch {epoch}: mean reward {R.mean():.3f} | train acc "
                f"{100*np.mean(corr):.1f}% | mean depth {np.mean(kd):.3f} | entropy {stats['policy_entropy']:.3f} | "
                f"KL(stage1) {stats['kl_to_stage1']:.4f} | clip frac {stats['clip_frac']:.3f} | degenerate groups {n_deg}/{len(pick)}")
        curve.append({"iter": it, "lambda": lam, "mean_reward": round(float(R.mean()), 4),
                      "train_accuracy_pct": round(100 * float(np.mean(corr)), 2),
                      "mean_depth": round(float(np.mean(kd)), 4),
                      "degenerate_groups": n_deg, "n_groups": len(pick),
                      **{k_: round(float(v), 5) for k_, v in stats.items()}})
    return head, curve


# ----------------------------------------------------------------------------- main
def main():
    results = {
        "experiment": "TS-FB-ESRL proof-of-concept on ByteDance/Ouro-2.6B, frozen backbone, GSM8K",
        "paper_reference": "Untested Proposal B: Two-Stage Frozen-Backbone Exit-Switch RL (TS-FB-ESRL), eq:esrl_obj, eq:esrl_pg, Gate 4",
        "stage_mapping": {
            "paper_stage_1_fixed_depth_backbone_rl": "not run; released Ouro-2.6B used as theta_core and frozen",
            "prototype_stage_1": "paper Stage 2A cached-trace supervised warmstart (BCE vs oracle earliest-agreement loops)",
            "prototype_stage_2": "paper Stage 2B on-policy KV-coupled exit RL (GRPO clipped surrogate, group-normalized advantage)",
        },
        "hardware": {"gpu": GPU_NAME, "vram_gb": round(TOTAL_VRAM_GB, 2), "torch": torch.__version__,
                     "cuda": torch.version.cuda, "transformers": transformers.__version__,
                     "python": platform.python_version(), "power_limit_w": POWER_LIMIT_W, "nvml_power_available": POWER_OK},
        "model": {"model_id": MODEL_ID, "dtype": "float16", "parameters": N_PARAMS, "K_max": K_MAX,
                  "num_hidden_layers": N_LAYERS, "hidden_size": HIDDEN, "backbone_frozen": True},
        "dataset": {"name": "openai/gsm8k (main)", "train_indices_from_train_split": TRAIN_IDS,
                    "test_indices_from_test_split": TEST_IDS, "fewshot": 2, "decoding": "greedy",
                    "max_new_tokens": MAX_NEW_TOKENS, "seed": SEED},
        "config": {"lambdas": LAMBDAS, "group_size": GROUP_SIZE, "prompts_per_iter": PROMPTS_PER_ITER,
                   "stage2_iters": STAGE2_ITERS, "ppo_epochs": PPO_EPOCHS, "clip_eps": CLIP_EPS, "kl_beta": KL_BETA,
                   "stage1_epochs": STAGE1_EPOCHS, "stage1_lr": STAGE1_LR, "stage2_lr": STAGE2_LR,
                   "eval_exit_threshold": EVAL_EXIT_THRESHOLD, "oracle_stable_agreement": ORACLE_STABLE,
                   "reward": "R = R_verif(y) - (lambda/|y|) * sum_t k_t   (eq:esrl_obj)",
                   "kv_early_exit": "true skip of remaining loop steps + KV carry-forward of the exit step (approximation used in the paper's earlier T4 true-skip run)"},
    }
    log("=== Correctness checks ===")
    results["correctness_checks"] = correctness_checks()

    # ---------------- Stage 1
    log("=== Stage 1 (paper Stage 2A): cached-trace warmstart ===")
    H, PRED, KLD = collect_cached_traces(TRAIN)
    kstar = oracle_earliest_agreement(PRED)
    ks_hist = [int((kstar == k).sum().item()) for k in range(1, K_MAX + 1)]
    agree_final = [round(float((PRED[:, k] == PRED[:, K_MAX - 1]).float().mean().item()), 4) for k in range(K_MAX)]
    mean_kl = [round(float(KLD[:, k].mean().item()), 5) for k in range(K_MAX)]
    log(f"  cached {H.shape[0]} solution-token positions | oracle k* histogram k=1..4: {ks_hist} | "
        f"top-1 agreement with loop 4: {agree_final} | mean KL to loop 4: {mean_kl}")
    head1 = ExitHead().to(DEVICE)
    n_head = sum(p.numel() for p in head1.parameters())
    s1_curve = train_stage1(head1, H, kstar)
    results["stage1"] = {"exit_head_parameters": n_head, "cached_positions": int(H.shape[0]),
                         "oracle_kstar_hist_k1_to_k4": ks_hist,
                         "top1_agreement_with_final_loop_k1_to_k4": agree_final,
                         "mean_kl_to_final_loop_k1_to_k4": mean_kl, "training_curve": s1_curve}
    stage1_state = {k: v.detach().clone() for k, v in head1.state_dict().items()}
    del H, PRED, KLD
    gc.collect()

    # ---------------- Stage 2
    log("=== Stage 2 (paper Stage 2B): on-policy KV-coupled exit RL ===")
    stage2_heads, stage2_curves = {}, {}
    for lam in LAMBDAS:
        hd, cv = train_stage2(lam, stage1_state, TRAIN)
        stage2_heads[lam] = hd
        stage2_curves[str(lam)] = cv
    results["stage2"] = {"training_curves": stage2_curves}

    # ---------------- Evaluation on held-out test set
    log("=== Held-out evaluation: GSM8K test 0..99 ===")
    evals = {}
    policies = [("static_k4", StaticPolicy()),
                ("ouro_gate_tau0.5", OuroGatePolicy(0.5)),
                ("ouro_gate_tau0.7", OuroGatePolicy(0.7)),
                ("stage1_exit_head", HeadPolicy(head1, "stage1", sample=False))]
    for lam in LAMBDAS:
        policies.append((f"stage2_exit_rl_lambda{lam}", HeadPolicy(stage2_heads[lam], f"stage2_{lam}", sample=False)))
    per_problem = {}
    for name, pol in policies:
        log(f"--- evaluating {name} ---")
        res, ps, peak = run_policy_on_set(TEST, pol, name)
        evals[name] = summarize_eval(res, ps, peak, name)
        per_problem[name] = [{"id": TEST[i]["id"], "gold": r["gold"], "pred": r["pred"], "correct": r["correct"],
                              "n_tokens": r["n_tokens"], "mean_depth": round(float(np.mean(r["depths"])), 3)}
                             for i, r in enumerate(res)]
        e = evals[name]
        log(f"  => {name}: acc {e['accuracy_pct']}% ({e['correct']}/{e['n_problems']}) | mean depth {e['mean_exit_depth']} | "
            f"{e['tokens_per_s']} tok/s | peak VRAM {e['peak_vram_gb']} GB | mean power {e['mean_power_w']} W")
    k4 = evals["static_k4"]["mean_exit_depth"]
    for name, e in evals.items():
        e["loop_reduction_pct_vs_static_k4"] = round(100.0 * (1.0 - e["mean_exit_depth"] / k4), 2)
    results["evaluation"] = evals
    results["per_problem"] = per_problem

    # ---------------- Gate 4 check
    gate4 = {}
    for lam in LAMBDAS:
        s2 = evals[f"stage2_exit_rl_lambda{lam}"]
        comps = {}
        for b in ["ouro_gate_tau0.5", "ouro_gate_tau0.7", "stage1_exit_head"]:
            bb = evals[b]
            iso = s2["accuracy_pct"] >= bb["accuracy_pct"]
            red = 100.0 * (1.0 - s2["mean_exit_depth"] / bb["mean_exit_depth"])
            comps[b] = {"baseline_accuracy_pct": bb["accuracy_pct"], "stage2_accuracy_pct": s2["accuracy_pct"],
                        "iso_accuracy_or_better": iso, "baseline_mean_depth": bb["mean_exit_depth"],
                        "stage2_mean_depth": s2["mean_exit_depth"], "depth_reduction_pct_vs_baseline": round(red, 2),
                        "passes_gate4_vs_this_baseline": bool(iso and red >= 10.0)}
        gate4[f"lambda{lam}"] = comps
    results["gate4_check"] = {
        "criterion": "Pass: >= 10% lower mean k at iso-accuracy vs training-free confidence thresholding. "
                     "Kill Stage 2B RL if post-hoc calibrated confidence matches learned exit RL within 10% compute. "
                     "iso-accuracy is operationalized as stage2 accuracy >= baseline accuracy on the same 100 problems.",
        "comparisons": gate4}

    # ---------------- backbone integrity
    log("Computing backbone SHA-256 / L2 fingerprint after training ...")
    fp_after = backbone_fingerprint()
    delta = abs(fp_after["l2_norm"] - FP_BEFORE["l2_norm"])
    results["backbone_integrity"] = {"before": FP_BEFORE, "after": fp_after,
                                     "sha256_identical": fp_after["sha256"] == FP_BEFORE["sha256"],
                                     "backbone_weight_delta_l2": delta,
                                     "backbone_weight_delta_is_zero": bool(delta == 0.0 and fp_after["sha256"] == FP_BEFORE["sha256"])}
    log(f"Backbone identical: {results['backbone_integrity']['backbone_weight_delta_is_zero']} | L2 delta {delta}")
    results["peak_vram_gb_overall"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    results["runtime_s"] = round(time.perf_counter() - T_START, 1)

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    log(f"Saved {RESULTS_PATH}")
    make_chart(results)
    log(f"Saved {CHART_PATH}")
    print_summary(results)
    return results


def make_chart(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    ax = axes[0]
    for lam, cv in results["stage2"]["training_curves"].items():
        ax.plot([c["iter"] for c in cv], [c["mean_reward"] for c in cv], marker="o", label=f"lambda={lam}")
    ax.set_xlabel("Stage 2 iteration"); ax.set_ylabel("mean reward"); ax.set_title("Stage 2 reward"); ax.grid(alpha=0.3); ax.legend()
    ax = axes[1]
    for lam, cv in results["stage2"]["training_curves"].items():
        xs = [c["iter"] for c in cv]
        ax.plot(xs, [c["mean_depth"] for c in cv], marker="o", label=f"mean depth lambda={lam}")
        ax.plot(xs, [c["kl_to_stage1"] for c in cv], marker="s", linestyle="--", label=f"KL to Stage 1 lambda={lam}")
    ax.set_xlabel("Stage 2 iteration"); ax.set_title("Stage 2 depth and KL to Stage 1"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax = axes[2]
    for name, e in results["evaluation"].items():
        ax.scatter(e["mean_exit_depth"], e["accuracy_pct"], s=70, label=name)
    # Run IDs stay literal. A legend keeps those labels off the dots and the border.
    ax.legend(fontsize=7, loc="center left", frameon=True, borderpad=0.4)
    ax.set_xlim(0.85, 4.25)
    ax.set_ylim(42, 92)
    ax.set_xlabel("mean loop depth k_bar"); ax.set_ylabel("GSM8K test accuracy (%)")
    ax.set_title("Accuracy vs depth (held-out 100 GSM8K test)"); ax.grid(alpha=0.3)
    fig.suptitle(f"TS-FB-ESRL proof-of-concept, frozen {MODEL_ID}, {results['hardware']['gpu']}")
    fig.tight_layout()
    fig.savefig(CHART_PATH, dpi=150)
    plt.close(fig)


def print_summary(results):
    print("\n================ TS-FB-ESRL SUMMARY ================")
    for name, e in results["evaluation"].items():
        print(f"{name:28s} acc {e['accuracy_pct']:6.2f}%  mean depth {e['mean_exit_depth']:.3f}  "
              f"loop reduction vs K=4 {e['loop_reduction_pct_vs_static_k4']:6.2f}%  tok/s {e['tokens_per_s']:7.2f}  "
              f"J/tok {e['joules_per_token']}")
    print("Backbone unchanged:", results["backbone_integrity"]["backbone_weight_delta_is_zero"])
    print("Gate 4:", json.dumps(results["gate4_check"]["comparisons"], indent=1))
    print(f"Runtime {results['runtime_s']} s | peak VRAM {results['peak_vram_gb_overall']} GB")


if __name__ == "__main__":
    main()
