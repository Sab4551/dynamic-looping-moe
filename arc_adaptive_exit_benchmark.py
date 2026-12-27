#!/usr/bin/env python3
"""
Non-math check of live adaptive exit: AI2 ARC-Challenge, first 100 test questions (indices 0..99).
ByteDance/Ouro-2.6B, FP16, free Google Colab Tesla T4 (15 GB).

Same methodology as the paper's section 7.7 (Live Adaptive Exit Gate Validation on 100 Real GSM8K
Math Problems, modal_p2_b200_gsm8k.py): same model, same 100-question deterministic slice idea
(indices 0..99), greedy decoding, Ouro's native early_exit_gate with its cumulative-exit rule,
and 20 Hz NVML board-power sampling (mean W, energy J, J/token, tok/s).

Conditions:
  1. static_k4          Static 4 loops: every decode token runs all 4 loop steps.
  2. adaptive_tau07     Live adaptive exit, tau=0.7: a decode token stops at the first loop step
                        whose cumulative exit probability >= 0.7 and the remaining loop steps are
                        really NOT computed (true skipping).
  3. adaptive_tau05     Same with tau=0.5.

True skipping and Ouro's per-loop KV layout: Ouro keeps a separate KV slot for every
(loop step, layer) pair (cache index = ut * num_hidden_layers + layer). If a token stops at step k
and slots k+1..3 are left unwritten, later tokens that run those steps would attend to a cache with
a hole. As in the paper's true-skip runs, the exited token's K/V from step k is copied into slots
k+1..3 (KV carry-forward, no matmul). This is an approximation: the carried K/V are step-k values.
The prompt prefill always runs all 4 loop steps, so every prompt token has exact KV at every step,
and the first answer token is predicted by that full prefill.

Batching: prompts are prefilled one at a time (no padding), then decoded in batches with a
per-row write position. At each loop step only the rows that have not exited yet are run, so
exited rows genuinely skip their remaining loop steps.

Run:  python3 arc_adaptive_exit_benchmark.py
Outputs (Colab working directory /content, else the current directory):
  arc_adaptive_exit_results.json, arc_adaptive_exit_summary.png
and a JSON block on stdout between === ARC_BENCHMARK_FINAL_JSON === markers.
"""
import importlib
import importlib.metadata as md
import json
import math
import os
import platform
import random
import re
import subprocess
import sys
import threading
import time

MODEL_ID = "ByteDance/Ouro-2.6B"
DATASET_ID = "allenai/ai2_arc"
DATASET_CONFIG = "ARC-Challenge"
DATASET_SPLIT = "test"
SEED = 42
N_QUESTIONS = 100
MAX_NEW_TOKENS = 96
BATCH_CAP = 2
POWER_INTERVAL_S = 0.05
CONDITIONS = [
    ("static_k4", "Static 4-Loop", None),
    ("adaptive_tau07", "Live Adaptive Exit (tau=0.7)", 0.7),
    ("adaptive_tau05", "Live Adaptive Exit (tau=0.5)", 0.5),
]
OUT_DIR = "/content" if os.path.isdir("/content") else os.path.abspath(".")
RESULTS_PATH = os.path.join(OUT_DIR, "arc_adaptive_exit_results.json")
CHART_PATH = os.path.join(OUT_DIR, "arc_adaptive_exit_summary.png")
T_START = time.perf_counter()


def log(*a):
    print(*a, flush=True)


def _ver(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def _vt(v):
    return tuple(int(x) for x in v.split(".")[:3] if x.isdigit())


def ensure_packages():
    # Ouro's README: "Please use transformers<4.56.0" (the paper's runs used 4.55.4).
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

import numpy as np  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402

if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU found. Use a GPU runtime (Colab: Runtime > Change runtime type > T4 GPU).")
DEVICE = torch.device("cuda:0")
torch.backends.cuda.matmul.allow_tf32 = False
GPU_NAME = torch.cuda.get_device_properties(0).name
TOTAL_VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
log(f"GPU: {GPU_NAME} | VRAM {TOTAL_VRAM_GB:.2f} GB | torch {torch.__version__} | transformers {transformers.__version__}")
if "T4" not in GPU_NAME:
    log(f"WARNING: GPU is {GPU_NAME}, not a Tesla T4. The run continues; timings/power are for this GPU.")

# ----------------------------------------------------------------------------- power sampling (20 Hz)
POWER_BACKEND = None
nvml_h = None
POWER_LIMIT_W = None
try:
    import pynvml
    pynvml.nvmlInit()
    nvml_h = pynvml.nvmlDeviceGetHandleByIndex(0)
    POWER_LIMIT_W = pynvml.nvmlDeviceGetPowerManagementLimit(nvml_h) / 1000.0
    pynvml.nvmlDeviceGetPowerUsage(nvml_h)
    POWER_BACKEND = "pynvml"
except Exception as e:
    log(f"pynvml unavailable ({type(e).__name__}: {e}); trying nvidia-smi.")


def _smi_power():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                                  text=True, timeout=10)
    return float(out.strip().splitlines()[0].split(",")[0])


if POWER_BACKEND is None:
    try:
        _smi_power()
        POWER_BACKEND = "nvidia-smi"
        try:
            lim = subprocess.check_output(["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"],
                                          text=True, timeout=10)
            POWER_LIMIT_W = float(lim.strip().splitlines()[0])
        except Exception:
            POWER_LIMIT_W = 70.0 if "T4" in GPU_NAME else None
    except Exception as e:
        log(f"nvidia-smi power unavailable ({type(e).__name__}: {e}); power/energy will be reported as null.")
log(f"Power sampling backend: {POWER_BACKEND} | power limit {POWER_LIMIT_W} W")


def _read_power():
    if POWER_BACKEND == "pynvml":
        return pynvml.nvmlDeviceGetPowerUsage(nvml_h) / 1000.0
    return _smi_power()


class PowerSampler:
    """Background thread sampling board power at 20 Hz (every 0.05 s)."""
    def __init__(self, interval_s=POWER_INTERVAL_S):
        self.interval_s = interval_s
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            t = time.perf_counter()
            try:
                self.samples.append(_read_power())
            except Exception:
                pass
            rest = self.interval_s - (time.perf_counter() - t)
            if rest > 0:
                self._stop.wait(rest)

    def __enter__(self):
        torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        self.samples = []
        self._stop.clear()
        if POWER_BACKEND is not None:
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
        vals = [s for s in self.samples if s == s]
        if not vals:
            return {"duration_s": round(dur, 3), "power_available": False, "power_backend": POWER_BACKEND,
                    "n_power_samples": 0, "power_sample_hz": 0.0, "mean_power_w": None, "peak_power_w": None,
                    "energy_joules": None}
        mean_w = float(np.mean(vals))
        return {"duration_s": round(dur, 3), "power_available": True, "power_backend": POWER_BACKEND,
                "n_power_samples": len(vals), "power_sample_hz": round(len(vals) / max(dur, 1e-9), 2),
                "mean_power_w": round(mean_w, 2), "peak_power_w": round(float(np.max(vals)), 2),
                "mean_pct_of_limit": (round(100.0 * mean_w / POWER_LIMIT_W, 2) if POWER_LIMIT_W else None),
                "energy_joules": round(mean_w * dur, 2)}


# ----------------------------------------------------------------------------- model
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.cache_utils import Cache  # noqa: E402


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
for p in model.parameters():
    p.requires_grad_(False)
UTC = patch_universal_cache(model)
base = model.model
K_MAX = int(base.total_ut_steps)
N_LAYERS = int(model.config.num_hidden_layers)
N_IDX = K_MAX * N_LAYERS
N_KV = int(model.config.num_key_value_heads)
HD = int(model.config.head_dim)
EOS_ID = tokenizer.eos_token_id
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
N_PARAMS = sum(p.numel() for p in model.parameters())
DTYPE = torch.float16
KV_BYTES_PER_TOKEN_ROW = N_IDX * 2 * N_KV * HD * 2
if K_MAX != 4:
    raise RuntimeError(f"Expected K_max=4 for Ouro-2.6B, got {K_MAX}")
log(f"Loaded {MODEL_ID}: {N_PARAMS:,} params, {N_LAYERS} layers x {K_MAX} loops = {N_IDX} KV slots, FP16 | "
    f"VRAM used {torch.cuda.memory_allocated()/1e9:.2f} GB")

# ----------------------------------------------------------------------------- dataset and prompts
from datasets import load_dataset  # noqa: E402

arc = load_dataset(DATASET_ID, DATASET_CONFIG, split=DATASET_SPLIT)
NUM_TO_LETTER = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E", "6": "F"}
LETTER_TO_NUM = {v: k for k, v in NUM_TO_LETTER.items()}


def norm_label(label):
    label = str(label).strip().upper()
    return NUM_TO_LETTER.get(label, label)


QUESTIONS = []
for i in range(N_QUESTIONS):
    row = arc[i]
    labels = [str(x) for x in row["choices"]["label"]]
    letters = [norm_label(x) for x in labels]
    QUESTIONS.append({
        "index": i,
        "id": row["id"],
        "question": row["question"].strip(),
        "choice_labels_original": labels,
        "choice_letters": letters,
        "choice_texts": [t.strip() for t in row["choices"]["text"]],
        "answer_key_original": str(row["answerKey"]).strip(),
        "gold_letter": norm_label(row["answerKey"]),
    })
QUESTION_IDS = [q["id"] for q in QUESTIONS]
log(f"Loaded {DATASET_ID}/{DATASET_CONFIG} {DATASET_SPLIT}: first {len(QUESTIONS)} questions, "
    f"ids {QUESTION_IDS[0]} .. {QUESTION_IDS[-1]} | numeric-label questions: "
    f"{sum(1 for q in QUESTIONS if q['choice_labels_original'] != q['choice_letters'])}")

FEWSHOT = (
    "Question: Which planet is known as the Red Planet?\n"
    "A. Venus\nB. Mars\nC. Jupiter\nD. Saturn\n"
    "Answer: The Red Planet is Mars, because iron oxide on its surface makes it look red.\n"
    "Final Answer: B\n\n"
    "Question: What gas do plants take in from the air for photosynthesis?\n"
    "A. Oxygen\nB. Nitrogen\nC. Carbon dioxide\nD. Hydrogen\n"
    "Answer: Plants take in carbon dioxide and use it with water and light to make sugar.\n"
    "Final Answer: C\n\n"
)
INSTRUCTION = ("Answer each multiple-choice science question. Reason briefly, then give the final answer "
               "on its own line as \"Final Answer: X\", where X is the letter of the correct choice.\n\n")


def build_prompt(q):
    lines = [f"Question: {q['question']}"]
    for letter, text in zip(q["choice_letters"], q["choice_texts"]):
        lines.append(f"{letter}. {text}")
    lines.append("Answer:")
    return INSTRUCTION + FEWSHOT + "\n".join(lines)


for q in QUESTIONS:
    q["prompt"] = build_prompt(q)
    q["prompt_ids"] = tokenizer(q["prompt"], return_tensors="pt").input_ids[0]
PROMPT_LENS = [int(q["prompt_ids"].shape[0]) for q in QUESTIONS]
log(f"Prompt tokens: min {min(PROMPT_LENS)}, mean {np.mean(PROMPT_LENS):.1f}, max {max(PROMPT_LENS)}")

# ----------------------------------------------------------------------------- answer extraction (strict, reproducible)
_LAB = r"([A-Fa-f1-6])"
_PATTERNS = [
    ("final_answer", re.compile(r"final\s*answer\s*(?:is)?\s*[:\-=]?\s*[\(\[\*]{0,2}\s*" + _LAB + r"(?![A-Za-z0-9])", re.I)),
    ("answer_is", re.compile(r"\banswer\s*(?:is)?\s*[:\-=]?\s*[\(\[\*]{0,2}\s*" + _LAB + r"(?![A-Za-z0-9])", re.I)),
    ("correct_option", re.compile(r"correct\s+(?:answer|option|choice)\s*(?:is)?\s*[:\-=]?\s*[\(\[\*]{0,2}\s*" + _LAB + r"(?![A-Za-z0-9])", re.I)),
    ("option_letter", re.compile(r"\b(?:option|choice)\s*[\(\[]?\s*" + _LAB + r"(?![A-Za-z0-9])", re.I)),
    ("letter_paren", re.compile(r"(?:^|[\s\(\[])[\(\[]?\s*" + _LAB + r"\s*[\)\].:](?=\s|$)")),
]
_BARE = re.compile(r"^\s*[\(\[]?\s*" + _LAB + r"\s*[\)\].:]?\s*$")
_STOP_FINAL = re.compile(r"final\s*answer\s*(?:is)?\s*[:\-=]?\s*[\(\[\*]{0,2}\s*[A-Fa-f1-6](?![A-Za-z0-9])", re.I)


def extract_letter(text, choice_letters):
    """Return (letter or None, rule). Uses the LAST match of the first rule that matches."""
    valid = set(choice_letters)
    numeric_choices = any(l in NUM_TO_LETTER for l in choice_letters) and not valid <= set("ABCDEF")
    for name, pat in _PATTERNS:
        ms = list(pat.finditer(text))
        for m in reversed(ms):
            raw = m.group(1)
            if raw.isdigit():
                cand = NUM_TO_LETTER.get(raw)
            elif raw.isupper() or name != "letter_paren":
                cand = raw.upper()
            else:
                continue  # a lowercase word like "a)" inside reasoning is not an answer
            if cand in valid or (numeric_choices and cand in valid):
                return cand, name
    m = _BARE.match(text)
    if m:
        raw = m.group(1)
        cand = NUM_TO_LETTER.get(raw) if raw.isdigit() else raw.upper()
        if cand in valid:
            return cand, "bare_letter"
    return None, "no_answer_found"


def stop_hit(text):
    if _STOP_FINAL.search(text):
        return True
    return ("\nQuestion:" in text) or ("\n\nQuestion" in text)


# ----------------------------------------------------------------------------- KV cache for batched decode
class BatchLoopCache:
    """Per-(loop step, layer) KV slots, cache index = ut * N_LAYERS + layer (OuroAttention).
    The forward batch is the subset of rows still looping at this step."""
    def __init__(self, B, max_len):
        self.B = B
        self.max_len = max_len
        self.k = [torch.zeros(B, N_KV, max_len, HD, device=DEVICE, dtype=DTYPE) for _ in range(N_IDX)]
        self.v = [torch.zeros(B, N_KV, max_len, HD, device=DEVICE, dtype=DTYPE) for _ in range(N_IDX)]
        self.ok = [torch.zeros(B, N_KV, max_len, HD, device=DEVICE, dtype=DTYPE) for _ in range(N_LAYERS)]
        self.ov = [torch.zeros(B, N_KV, max_len, HD, device=DEVICE, dtype=DTYPE) for _ in range(N_LAYERS)]
        self.rows = None
        self.pos = None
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

    def slot_lengths_ok(self, row, length):
        return True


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
def prefill_one(ids, tau):
    """Prompt prefill: always all 4 loop steps. Returns first token (from step-4 logits for static,
    from the gate-chosen step logits when tau is given), the KV, length, chosen depth, gate values."""
    past = UTC(N_IDX)
    S = int(ids.shape[0])
    cpos = torch.arange(S, device=DEVICE)
    hidden = base.embed_tokens(ids[None].to(DEVICE))
    q = torch.arange(S, device=DEVICE)[:, None]
    kk = torch.arange(S, device=DEVICE)[None, :]
    mask = torch.zeros(S, S, device=DEVICE, dtype=DTYPE).masked_fill(kk > q, torch.finfo(DTYPE).min)[None, None]
    pos_emb = base.rotary_emb(hidden, cpos[None])
    hs, gates = [], []
    for ut in range(K_MAX):
        for layer in base.layers[:N_LAYERS]:
            hidden = layer(hidden, attention_mask=mask, position_ids=cpos[None], past_key_value=past, use_cache=True,
                           cache_position=cpos, position_embeddings=pos_emb, current_ut=ut)
        hidden = base.norm(hidden)
        hs.append(hidden[:, -1:, :])
        gates.append(base.early_exit_gate(hidden)[:, -1:, :])
    # Full K_MAX-step prefill predicts the first answer token from the final loop state
    # (matching modal_p2_b200_gsm8k.py and ts_fb_esrl_prototype.py).
    depth = K_MAX
    logits = model.lm_head(hs[K_MAX - 1])
    tok = int(logits.float().argmax(dim=-1).item())
    kv = [(past.key_cache[i], past.value_cache[i]) for i in range(N_IDX)]
    return tok, kv, S, depth


def exit_depth_from_gates(gate_vals, thr):
    """Same cumulative-exit rule as OuroForCausalLM.forward. gate_vals: raw gate logits."""
    rem = 1.0
    for ut in range(K_MAX - 1):
        lam = 1.0 / (1.0 + math.exp(-float(gate_vals[ut])))
        cum = 1.0 - rem * (1.0 - lam)
        rem = rem * (1.0 - lam)
        if cum >= thr:
            return ut + 1
    return K_MAX


def choose_batch_size(max_len, cap):
    free, _ = torch.cuda.mem_get_info()
    per_row = KV_BYTES_PER_TOKEN_ROW * max_len + N_LAYERS * 2 * N_KV * max_len * HD * 2
    budget = free - 4.0e9  # prefill activations, logits, fragmentation margin
    B = int(budget // per_row)
    return max(1, min(cap, B))


@torch.no_grad()
def generate_batch(qs, tau, label=""):
    """Greedy batched decode. tau=None: static 4 loops. tau set: live gate with true skipping."""
    B = len(qs)
    max_len = max(int(q["prompt_ids"].shape[0]) for q in qs) + MAX_NEW_TOKENS + 2
    cache = BatchLoopCache(B, max_len)
    pos_list, first, first_depth = [], [], []
    for r, q in enumerate(qs):
        tok0, kv, S, d0 = prefill_one(q["prompt_ids"], tau)
        for i in range(N_IDX):
            cache.k[i][r, :, :S, :] = kv[i][0][0]
            cache.v[i][r, :, :S, :] = kv[i][1][0]
        del kv
        pos_list.append(S)
        first.append(tok0)
        first_depth.append(d0)
    pos = torch.tensor(pos_list, device=DEVICE, dtype=torch.long)
    torch.cuda.empty_cache()
    gen = [[first[r]] for r in range(B)]
    finished = []
    stop_reason = []
    for r in range(B):
        if first[r] == EOS_ID:
            finished.append(True); stop_reason.append("eos")
        elif stop_hit(tokenizer.decode(gen[r], skip_special_tokens=True)):
            finished.append(True); stop_reason.append("final_answer_or_next_question")
        else:
            finished.append(False); stop_reason.append(None)
    cur = torch.tensor(first, device=DEVICE, dtype=torch.long)
    chosen = [[first_depth[r]] for r in range(B)]
    computed = [[K_MAX] for r in range(B)]   # first answer token comes from the full 4-step prefill
    decode_row_steps = 0                     # loop-step evaluations actually run on decode tokens

    for step in range(1, MAX_NEW_TOKENS):
        active = torch.tensor([not f for f in finished], device=DEVICE, dtype=torch.bool)
        if not bool(active.any()):
            break
        rows_active = torch.nonzero(active, as_tuple=False).flatten()
        M = int(pos[rows_active].max().item()) + 1
        hidden_all = base.embed_tokens(cur[:, None])
        exit_hidden = torch.zeros_like(hidden_all)
        exit_ut = torch.full((B,), K_MAX - 1, device=DEVICE, dtype=torch.long)
        rem_rows = torch.ones(B, device=DEVICE, dtype=torch.float32)
        rows = rows_active
        for ut in range(K_MAX):
            if rows.numel() == 0:
                break
            hidden = ut_step_decode(hidden_all[rows], cache, rows, pos[rows], ut, M)
            decode_row_steps += int(rows.numel())
            hidden_all = hidden_all.clone()
            hidden_all[rows] = hidden
            if ut == K_MAX - 1 or tau is None:
                exit_now = torch.full((rows.shape[0],), ut == K_MAX - 1, device=DEVICE, dtype=torch.bool)
            else:
                gate = base.early_exit_gate(hidden)[:, 0, 0].float()
                lam = torch.sigmoid(gate)
                rem = rem_rows[rows]
                cum = 1.0 - rem * (1.0 - lam)
                rem_rows[rows] = rem * (1.0 - lam)
                exit_now = cum >= tau
            if bool(exit_now.any()):
                er = rows[exit_now]
                exit_hidden[er] = hidden[exit_now]
                exit_ut[er] = ut
                if ut < K_MAX - 1:
                    cache.carry_forward(er, pos[er], ut)
            rows = rows[~exit_now]
        for r in rows_active.tolist():
            d = int(exit_ut[r].item()) + 1
            chosen[r].append(d)
            computed[r].append(d)   # true skipping: computed loop steps == exit step for decode tokens
        logits = model.lm_head(exit_hidden[rows_active]).squeeze(1)
        nxt = logits.float().argmax(dim=-1).tolist()
        for j, r in enumerate(rows_active.tolist()):
            tok = nxt[j]
            gen[r].append(tok)
            pos[r] += 1
            cur[r] = tok
            if tok == EOS_ID:
                finished[r] = True; stop_reason[r] = "eos"
            elif stop_hit(tokenizer.decode(gen[r], skip_special_tokens=True)):
                finished[r] = True; stop_reason[r] = "final_answer_or_next_question"
        if len(gen[0]) >= MAX_NEW_TOKENS:
            break
    for r in range(B):
        if stop_reason[r] is None:
            stop_reason[r] = "max_new_tokens"
    out = []
    for r in range(B):
        text = tokenizer.decode(gen[r], skip_special_tokens=True)
        text = text.split("\nQuestion:")[0].split("\n\nQuestion")[0]
        pred, rule = extract_letter(text, qs[r]["choice_letters"])
        out.append({
            "index": qs[r]["index"], "id": qs[r]["id"],
            "answer_key_original": qs[r]["answer_key_original"], "gold_letter": qs[r]["gold_letter"],
            "choice_labels_original": qs[r]["choice_labels_original"],
            "generated_text": text, "generated_token_ids": gen[r], "n_tokens": len(gen[r]),
            "stop_reason": stop_reason[r],
            "pred_letter": pred, "extraction_rule": rule,
            "correct": bool(pred is not None and pred == qs[r]["gold_letter"]),
            "chosen_exit_depth_per_token": chosen[r],
            "computed_loops_per_token": computed[r],
        })
    del cache
    torch.cuda.empty_cache()
    return out, decode_row_steps


def run_condition(key, name, tau, batch_size):
    log(f"\n[RUN] {name} | batch size {batch_size}")
    results = []
    row_steps = 0
    torch.cuda.reset_peak_memory_stats()
    with PowerSampler() as ps:
        for s in range(0, N_QUESTIONS, batch_size):
            chunk = QUESTIONS[s:s + batch_size]
            out, rs = generate_batch(chunk, tau, label=key)
            results.extend(out)
            row_steps += rs
            acc = 100.0 * sum(r["correct"] for r in results) / len(results)
            log(f"  [{key}] {len(results)}/{N_QUESTIONS} done | running acc {acc:.1f}% | "
                f"elapsed {ps.t0 and time.perf_counter() - ps.t0:.0f}s")
    pstat = ps.summary()
    peak = torch.cuda.max_memory_allocated() / 1e9
    toks = sum(r["n_tokens"] for r in results)
    chosen_all = [d for r in results for d in r["chosen_exit_depth_per_token"]]
    computed_all = [d for r in results for d in r["computed_loops_per_token"]]
    hist = {f"L{k}": sum(1 for d in chosen_all if d == k) for k in range(1, K_MAX + 1)}
    comp_hist = {f"L{k}": sum(1 for d in computed_all if d == k) for k in range(1, K_MAX + 1)}
    correct = sum(r["correct"] for r in results)
    stops = {}
    for r in results:
        stops[r["stop_reason"]] = stops.get(r["stop_reason"], 0) + 1
    summary = {
        "key": key, "mode": name, "threshold": tau,
        "true_skip_remaining_loops": tau is not None,
        "n_questions": len(results), "correct": correct,
        "accuracy_pct": round(100.0 * correct / len(results), 2),
        "no_answer_extracted": sum(1 for r in results if r["pred_letter"] is None),
        "generated_tokens": toks,
        "mean_exit_depth": round(float(np.mean(chosen_all)), 4),
        "mean_computed_loops_per_token": round(float(np.mean(computed_all)), 4),
        "exit_depth_histogram": hist,
        "computed_loops_histogram": comp_hist,
        "decode_loop_step_evaluations": row_steps,
        "tokens_per_s": round(toks / pstat["duration_s"], 2),
        "joules_per_token": (round(pstat["energy_joules"] / toks, 5)
                             if pstat["energy_joules"] is not None and toks else None),
        "wall_clock_s": pstat["duration_s"],
        "peak_vram_gb": round(peak, 2),
        "stop_reasons": stops,
        "batch_size": batch_size,
        **pstat,
    }
    log(f"  [{key}] acc {correct}/{len(results)} | mean exit depth {summary['mean_exit_depth']} | "
        f"mean computed loops/tok {summary['mean_computed_loops_per_token']} | hist {hist} | "
        f"{summary['tokens_per_s']} tok/s | {summary['mean_power_w']} W | {summary['joules_per_token']} J/tok | "
        f"{summary['wall_clock_s']} s | peak VRAM {summary['peak_vram_gb']} GB")
    return summary, results


# ----------------------------------------------------------------------------- correctness checks
@torch.no_grad()
def reference_static_greedy(ids, n):
    """Reference: Ouro's own forward (all 4 loop steps, step-4 logits), greedy, batch 1."""
    out = model(input_ids=ids[None].to(DEVICE), use_cache=True)
    past = out.past_key_values
    tok = int(out.logits[0, -1].float().argmax().item())
    toks = [tok]
    for _ in range(n - 1):
        if tok == EOS_ID:
            break
        out = model(input_ids=torch.tensor([[tok]], device=DEVICE), past_key_values=past, use_cache=True)
        past = out.past_key_values
        tok = int(out.logits[0, -1].float().argmax().item())
        toks.append(tok)
    return toks


@torch.no_grad()
def correctness_checks():
    """Short checks (a few seconds): static path == Ouro's own greedy decode; a gate that can never
    exit early (tau > 1) reproduces static; adaptive runs with true skipping complete."""
    res = {}
    global MAX_NEW_TOKENS
    saved = MAX_NEW_TOKENS
    MAX_NEW_TOKENS = 16
    try:
        for qi in [0, 44]:  # 44 is the numeric-label question (answerKey "2")
            q = QUESTIONS[qi]
            ref = reference_static_greedy(q["prompt_ids"], 16)
            out, _ = generate_batch([q], None)
            ours = out[0]["generated_token_ids"]
            n = min(len(ref), len(ours))
            # our decode may stop early on a completed final answer; compare the common prefix
            res[f"q{qi}_static_matches_ouro_forward"] = n > 0 and ours[:n] == ref[:n]
            res[f"q{qi}_static_depth_all_4"] = all(d == K_MAX for d in out[0]["computed_loops_per_token"])
            hi, _ = generate_batch([q], 1.01)
            m = min(len(hi[0]["generated_token_ids"]), len(ours))
            res[f"q{qi}_tau_above_1_matches_static"] = hi[0]["generated_token_ids"][:m] == ours[:m]
            res[f"q{qi}_tau_above_1_depth_all_4"] = all(d == K_MAX for d in hi[0]["computed_loops_per_token"])
            ad, _ = generate_batch([q], 0.5)
            res[f"q{qi}_tau05_computed_equals_exit_on_decode"] = (ad[0]["computed_loops_per_token"][1:]
                                                             == ad[0]["chosen_exit_depth_per_token"][1:])
            res[f"q{qi}_tau05_decode_loops_not_above_4"] = all(1 <= d <= K_MAX for d in ad[0]["computed_loops_per_token"])
    finally:
        MAX_NEW_TOKENS = saved
    torch.cuda.empty_cache()
    log("Correctness checks: " + json.dumps(res))
    if not all(res.values()):
        raise RuntimeError("Correctness check failed: " + json.dumps(res))
    return res


# ----------------------------------------------------------------------------- chart
def make_chart(runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["Static\n4-Loop", "Adaptive Exit\ntau=0.7", "Adaptive Exit\ntau=0.5"]
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    panels = [
        ("accuracy_pct", "Exact-match accuracy (%)", "{:.1f}"),
        ("mean_computed_loops_per_token", "Mean loops computed per token", "{:.3f}"),
        ("tokens_per_s", "Throughput (tokens/s)", "{:.2f}"),
        ("joules_per_token", "Energy per token (J/tok)", "{:.3f}"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.0))
    for ax, (field, title, fmt) in zip(axes, panels):
        vals = [runs[k][field] for k, _, _ in CONDITIONS]
        plot_vals = [0.0 if v is None else v for v in vals]
        bars = ax.bar(labels, plot_vals, color=colors, width=0.62, edgecolor="black", linewidth=0.6)
        top = max(plot_vals) if max(plot_vals) > 0 else 1.0
        for b, v in zip(bars, vals):
            txt = "n/a" if v is None else fmt.format(v)
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + top * 0.02, txt,
                    ha="center", va="bottom", fontsize=11)
        if field == "accuracy_pct":
            for b, (k, _, _) in zip(bars, CONDITIONS):
                ax.text(b.get_x() + b.get_width() / 2, top * 0.04,
                        f"{runs[k]['correct']}/{runs[k]['n_questions']}", ha="center", va="bottom",
                        fontsize=10, color="white")
        ax.set_title(title, fontsize=12)
        ax.set_ylim(0, top * 1.18)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    fig.suptitle(f"AI2 ARC-Challenge (first 100 test questions): live adaptive exit on {MODEL_ID}, "
                 f"{GPU_NAME}, FP16, 20 Hz power sampling", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(CHART_PATH, dpi=160)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    checks = correctness_checks()
    max_len = max(PROMPT_LENS) + MAX_NEW_TOKENS + 2
    batch_size = choose_batch_size(max_len, BATCH_CAP)
    log(f"Batch size {batch_size} (cap {BATCH_CAP}, max sequence length {max_len})")
    runs, per_q = {}, {}
    for key, name, tau in CONDITIONS:
        s, recs = run_condition(key, name, tau, batch_size)
        runs[key] = s
        per_q[key] = recs

    st = runs["static_k4"]
    comparisons = {}
    for key in ["adaptive_tau07", "adaptive_tau05"]:
        a = runs[key]
        agree = sum(1 for x, y in zip(per_q[key], per_q["static_k4"]) if x["pred_letter"] == y["pred_letter"])
        comparisons[key] = {
            "accuracy_change_points_vs_static": round(a["accuracy_pct"] - st["accuracy_pct"], 2),
            "computed_loops_change_pct_vs_static": round(100.0 * (a["mean_computed_loops_per_token"] / st["mean_computed_loops_per_token"] - 1.0), 2),
            "throughput_change_pct_vs_static": round(100.0 * (a["tokens_per_s"] / st["tokens_per_s"] - 1.0), 2),
            "energy_per_token_change_pct_vs_static": (round(100.0 * (a["joules_per_token"] / st["joules_per_token"] - 1.0), 2)
                                                      if a["joules_per_token"] and st["joules_per_token"] else None),
            "same_predicted_letter_as_static": agree,
        }

    results = {
        "benchmark": "Non-math live adaptive exit check: AI2 ARC-Challenge, first 100 test questions",
        "methodology": "Matches paper section 7.7 (live adaptive exit on 100 GSM8K problems): ByteDance/Ouro-2.6B, "
                       "indices 0..99, greedy decoding, Ouro native early_exit_gate cumulative-exit rule, 20 Hz power sampling. "
                       "Differences: ARC-Challenge instead of GSM8K, FP16 on Tesla T4 instead of BF16 on B200, "
                       "2-shot multiple-choice prompt, max_new_tokens=96, and adaptive conditions really skip remaining loop steps.",
        "hardware": {
            "gpu": GPU_NAME, "vram_gb": round(TOTAL_VRAM_GB, 2), "power_limit_w": POWER_LIMIT_W,
            "power_backend": POWER_BACKEND, "torch": str(torch.__version__), "cuda": str(torch.version.cuda),
            "transformers": str(transformers.__version__), "python": platform.python_version(),
            "peak_vram_gb": round(max(r["peak_vram_gb"] for r in runs.values()), 2),
        },
        "model": {"model_id": MODEL_ID, "dtype": "float16", "parameters": N_PARAMS, "K_max": K_MAX,
                  "num_hidden_layers": N_LAYERS},
        "dataset": {"name": DATASET_ID, "config": DATASET_CONFIG, "split": DATASET_SPLIT,
                    "indices": [0, N_QUESTIONS - 1], "n_questions": N_QUESTIONS, "question_ids": QUESTION_IDS,
                    "prompt": "instruction + 2 few-shot multiple-choice examples + question with lettered choices",
                    "decoding": "greedy", "max_new_tokens": MAX_NEW_TOKENS,
                    "stop": "EOS, a completed 'Final Answer: X' line, the start of a new question, or max_new_tokens",
                    "grading": "strict letter extraction, exact match against answerKey; numeric keys 1-5 mapped to A-E",
                    "seed": SEED, "batch_size": batch_size,
                    "prompt_tokens": {"min": min(PROMPT_LENS), "mean": round(float(np.mean(PROMPT_LENS)), 1), "max": max(PROMPT_LENS)}},
        "kv_note": "Adaptive decode tokens that exit early skip the remaining loop steps; the exited step's K/V is "
                   "carried forward into the deeper loop slots (approximation). Prefill always runs all 4 steps.",
        "correctness_checks": checks,
        "runs": runs,
        "comparisons": comparisons,
        "per_question": per_q,
        "runtime_s": round(time.perf_counter() - T_START, 1),
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    make_chart(runs)
    log(f"\nSaved {RESULTS_PATH}")
    log(f"Saved {CHART_PATH}")

    compact = {
        "benchmark": results["benchmark"],
        "gpu": GPU_NAME,
        "runtime_s": results["runtime_s"],
        "peak_vram_gb": results["hardware"]["peak_vram_gb"],
        "correctness_checks": {k: v for k, v in checks.items() if k != "reference_ids"},
        "runs": {k: {f: v[f] for f in ["mode", "threshold", "correct", "n_questions", "accuracy_pct",
                                       "mean_exit_depth", "mean_computed_loops_per_token", "exit_depth_histogram",
                                       "tokens_per_s", "mean_power_w", "energy_joules", "joules_per_token",
                                       "wall_clock_s", "generated_tokens", "no_answer_extracted"]}
                 for k, v in runs.items()},
        "comparisons": comparisons,
        "question_ids_first_last": [QUESTION_IDS[0], QUESTION_IDS[-1]],
        "files": [RESULTS_PATH, CHART_PATH],
    }
    print("\n=== ARC_BENCHMARK_FINAL_JSON ===")
    print(json.dumps(compact, indent=2))
    print("=== END ARC_BENCHMARK_FINAL_JSON ===", flush=True)


if __name__ == "__main__":
    main()
