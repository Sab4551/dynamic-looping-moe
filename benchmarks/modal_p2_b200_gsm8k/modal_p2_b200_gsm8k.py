"""
Priority 2 (IN FULL): Live Adaptive Exit Gate on 100 Real GSM8K Math Problems on NVIDIA B200
Runs ByteDance/Ouro-2.6B's REAL learned early_exit_gate on 100 real GSM8K test problems
(indices 0..99, 2-shot CoT, greedy decode, max_new_tokens=256, BF16) on NVIDIA B200 192GB.

Compares:
  1. Static K=4 (all tokens execute all 4 loops)
  2. Live Adaptive Gate + Naive Barrier (tau=0.5 and tau=0.7)
  3. Live Adaptive Gate + FS-CPQ Continuous Slot Refill (tau=0.5 and tau=0.7)

STRICT COST & SAFETY GUARANTEES:
- Ephemeral modal run ONLY.
- timeout=600, scaledown_window=10.
- Zero Modal Model API calls.
"""
import json
import math
import random
import re
import sys
import threading
import time
from pathlib import Path

import modal

app = modal.App("fscpq-p2-b200-gsm8k")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.7.0",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "transformers==4.55.4",
        "accelerate>=0.34.0",
        "safetensors>=0.4.5",
        "datasets>=2.20.0",
        "nvidia-ml-py>=12.535.0",
        "numpy>=1.26.0",
        "huggingface_hub>=0.25.0",
    )
)


@app.function(
    image=image,
    gpu="B200",
    timeout=600,
    scaledown_window=10,
)
def run_p2_b200_gsm8k() -> str:
    import gc
    import numpy as np
    import pynvml
    import torch
    import transformers
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import Cache

    t_wall0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = round(props.total_memory / 1e9, 2)

    pynvml.nvmlInit()
    nvml_h = pynvml.nvmlDeviceGetHandleByIndex(0)
    driver_ver = pynvml.nvmlSystemGetDriverVersion()
    if isinstance(driver_ver, bytes):
        driver_ver = driver_ver.decode("utf-8")
    power_limit_w = round(pynvml.nvmlDeviceGetPowerManagementLimit(nvml_h) / 1000.0, 2)
    idle_w = round(pynvml.nvmlDeviceGetPowerUsage(nvml_h) / 1000.0, 2)
    print(f"[GPU] {gpu_name} (sm_{props.major}{props.minor}), VRAM={vram_gb} GB, MaxP={power_limit_w} W, Idle={idle_w} W")

    class PowerSampler:
        def __init__(self, interval_s=0.05):
            self.interval_s = interval_s
            self.samples = []
            self._stop = threading.Event()
            self._thread = None

        def _run(self):
            while not self._stop.is_set():
                t = time.perf_counter()
                try:
                    pw = pynvml.nvmlDeviceGetPowerUsage(nvml_h) / 1000.0
                    util = pynvml.nvmlDeviceGetUtilizationRates(nvml_h)
                    self.samples.append((t, pw, float(util.gpu)))
                except Exception:
                    pass
                time.sleep(self.interval_s)

        def __enter__(self):
            torch.cuda.synchronize()
            self.t0 = time.perf_counter()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
            return self

        def __exit__(self, *args):
            torch.cuda.synchronize()
            self.t1 = time.perf_counter()
            self._stop.set()
            self._thread.join(timeout=2.0)

        def summary(self):
            dur = self.t1 - self.t0
            pws = [s[1] for s in self.samples] or [0.0]
            utils = [s[2] for s in self.samples] or [0.0]
            mean_w = float(np.mean(pws))
            peak_w = float(np.max(pws))
            energy_j = mean_w * dur
            return {
                "duration_s": round(dur, 3),
                "n_samples": len(pws),
                "power_limit_w": power_limit_w,
                "mean_power_w": round(mean_w, 2),
                "peak_power_w": round(peak_w, 2),
                "mean_pct_maxp": round(100.0 * mean_w / max(power_limit_w, 1.0), 2),
                "peak_pct_maxp": round(100.0 * peak_w / max(power_limit_w, 1.0), 2),
                "energy_joules": round(energy_j, 2),
                "mean_gpu_util_pct": round(float(np.mean(utils)), 1),
            }

    # Patch Cache for transformers 4.55.4 + Ouro
    def _add_cache_setter(name):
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

    def patch_universal_cache(m):
        mod = sys.modules[type(m.model).__module__]
        UTC = mod.UniversalTransformerCache
        if "get_mask_sizes" not in UTC.__dict__:
            def get_mask_sizes(self, cache_position, layer_idx=0):
                past = self.get_seq_length(layer_idx) if layer_idx < len(self.key_cache) else 0
                return cache_position.shape[0] + past, 0
            UTC.get_mask_sizes = get_mask_sizes
        return UTC

    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    MODEL_ID = "ByteDance/Ouro-2.6B"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    model.eval()
    patch_universal_cache(model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_id = tokenizer.eos_token_id
    n_params = sum(p.numel() for p in model.parameters())
    n_layers = int(model.config.num_hidden_layers)
    n_kv = int(model.config.num_key_value_heads)
    hd = int(model.config.head_dim)
    K_MAX = int(model.model.total_ut_steps)
    n_idx = K_MAX * n_layers
    print(f"[MODEL] {MODEL_ID} | params={n_params:,} | layers={n_layers} | n_kv={n_kv} | hd={hd} | K_max={K_MAX}")

    # Load 100 real GSM8K test problems (indices 0..99, 2-shot CoT greedy)
    N_QUESTIONS = 100
    MAX_NEW_TOKENS = 256
    gsm8k_test = load_dataset("openai/gsm8k", "main", split="test")
    QUESTIONS = [gsm8k_test[i]["question"].strip() for i in range(N_QUESTIONS)]
    GOLD_RAW = [gsm8k_test[i]["answer"] for i in range(N_QUESTIONS)]

    FEWSHOT = (
        "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
        "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
        "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. "
        "So there must have been 21 - 15 = 6. #### 6\n\n"
        "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
        "Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. #### 5\n\n"
    )
    PROMPTS = [FEWSHOT + "Question: " + q + "\nAnswer:" for q in QUESTIONS]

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

    GOLD = [extract_gsm8k_answer(a, is_gold=True) for a in GOLD_RAW]
    assert all(g is not None for g in GOLD)

    prompt_ids_list = [tokenizer(p, return_tensors="pt").input_ids[0] for p in PROMPTS]
    max_prompt_len = max(len(x) for x in prompt_ids_list)
    max_total_len = max_prompt_len + MAX_NEW_TOKENS + 2
    print(f"[GSM8K] {N_QUESTIONS} problems | prompt_len min={min(len(x) for x in prompt_ids_list)}, max={max_prompt_len}, max_total_len={max_total_len}")

    # Prefill all 100 prompts once (exact no-padding prompt KVs)
    prefill_k = []
    prefill_v = []
    prefill_first_tok = []
    with torch.inference_mode():
        for i, ids in enumerate(prompt_ids_list):
            out, hs, _ = model.model(input_ids=ids[None].to(device), use_cache=True)
            pk = out.past_key_values
            prefill_k.append([pk.key_cache[idx].clone() for idx in range(n_idx)])
            prefill_v.append([pk.value_cache[idx].clone() for idx in range(n_idx)])
            logits0 = model.lm_head(hs[-1][:, -1:, :])
            prefill_first_tok.append(int(logits0.argmax(dim=-1).item()))
    print(f"[PREFILL] All {N_QUESTIONS} prompts prefilled | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    # Dynamic multi-row KV cache supporting per-row write positions and per-row loop indices (ut_rows)
    class DynamicLoopCache:
        def __init__(self, B, max_len):
            self.B = B
            self.max_len = max_len
            self.k = [torch.zeros(B, n_kv, max_len, hd, device=device, dtype=torch.bfloat16) for _ in range(n_idx)]
            self.v = [torch.zeros(B, n_kv, max_len, hd, device=device, dtype=torch.bfloat16) for _ in range(n_idx)]
            self.ok = [torch.zeros(B, n_kv, max_len, hd, device=device, dtype=torch.bfloat16) for _ in range(n_layers)]
            self.ov = [torch.zeros(B, n_kv, max_len, hd, device=device, dtype=torch.bfloat16) for _ in range(n_layers)]
            self.ut_rows = torch.zeros(B, dtype=torch.long, device=device)
            self.pos_rows = torch.zeros(B, dtype=torch.long, device=device)
            self.rows_for_ut = []
            self.cur_max_len = 1

        def load_prompts(self, indices):
            for row, q_idx in enumerate(indices):
                L_i = prefill_k[q_idx][0].shape[2]
                for idx in range(n_idx):
                    self.k[idx][row, :, :L_i, :] = prefill_k[q_idx][idx][0]
                    self.v[idx][row, :, :L_i, :] = prefill_v[q_idx][idx][0]

        def set_step_state(self, ut_rows, pos_rows):
            self.ut_rows = ut_rows
            self.pos_rows = pos_rows
            self.rows_for_ut = [torch.nonzero(ut_rows == u, as_tuple=False).flatten() for u in range(K_MAX)]
            self.cur_max_len = int(pos_rows.max().item()) + 1

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            layer = layer_idx % n_layers
            M = self.cur_max_len
            ok = self.ok[layer][:, :, :M, :]
            ov = self.ov[layer][:, :, :M, :]
            for u in range(K_MAX):
                rows = self.rows_for_ut[u]
                if rows.numel() == 0:
                    continue
                idx = u * n_layers + layer
                p = self.pos_rows[rows]
                self.k[idx][rows, :, p, :] = key_states[rows, :, 0, :]
                self.v[idx][rows, :, p, :] = value_states[rows, :, 0, :]
                ok[rows] = self.k[idx][rows, :, :M, :]
                ov[rows] = self.v[idx][rows, :, :M, :]
            return ok, ov

        def copy_exit_kv_batch(self, rows_by_ut: dict, pos_rows_t: torch.Tensor):
            """Vectorized copy of exit-step KV into deeper loop slots for early-exited rows."""
            for exit_ut, row_list in rows_by_ut.items():
                if exit_ut >= K_MAX - 1 or not row_list:
                    continue
                r_t = torch.tensor(row_list, device=device, dtype=torch.long)
                p_t = pos_rows_t[r_t]
                for layer in range(n_layers):
                    src_idx = exit_ut * n_layers + layer
                    ks = self.k[src_idx][r_t, :, p_t, :]
                    vs = self.v[src_idx][r_t, :, p_t, :]
                    for u2 in range(exit_ut + 1, K_MAX):
                        dst_idx = u2 * n_layers + layer
                        self.k[dst_idx][r_t, :, p_t, :] = ks
                        self.v[dst_idx][r_t, :, p_t, :] = vs

        def get_seq_length(self, layer_idx=0):
            return self.cur_max_len - 1

    @torch.inference_mode()
    def ouro_one_step(hidden, cache, pos_rows, attn_mask):
        pos_ids = pos_rows[:, None]
        pos_emb = model.model.rotary_emb(hidden, pos_ids)
        for layer in model.model.layers[:n_layers]:
            hidden = layer(
                hidden,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                past_key_value=cache,
                use_cache=True,
                cache_position=None,
                position_embeddings=pos_emb,
                current_ut=0,
            )
        hidden = model.model.norm(hidden)
        gate = model.model.early_exit_gate(hidden)
        return hidden, gate

    def build_attn_mask(pos_rows, M):
        ar = torch.arange(M, device=device)[None, :]
        valid = ar <= pos_rows[:, None]
        mask = torch.zeros((len(pos_rows), 1, 1, M), device=device, dtype=torch.bfloat16)
        mask.masked_fill_(~valid[:, None, None, :], torch.finfo(torch.bfloat16).min)
        return mask

    def exit_decision_rows(gate, remaining, ut_rows, thr):
        lam = torch.sigmoid(gate.squeeze(-1).squeeze(-1)).float()
        cum = 1.0 - remaining * (1.0 - lam)
        new_rem = remaining * (1.0 - lam)
        last = ut_rows >= (K_MAX - 1)
        ex = (cum >= thr) | last
        new_rem = torch.where(last, remaining, new_rem)
        return ex, new_rem

    STOP_STRINGS = ("\nQuestion:", "\n\nQuestion")

    def has_stop_string(tok_ids):
        txt = tokenizer.decode(tok_ids, skip_special_tokens=True)
        return any(s in txt for s in STOP_STRINGS)

    def truncate_at_stop(txt: str) -> str:
        for s in STOP_STRINGS:
            if s in txt:
                txt = txt.split(s, 1)[0]
        return txt

    def score_gsm8k(gen_tokens_per_q):
        correct = 0
        for i in range(N_QUESTIONS):
            txt = truncate_at_stop(tokenizer.decode(gen_tokens_per_q[i], skip_special_tokens=True))
            pred = extract_gsm8k_answer(txt, is_gold=False)
            if pred is not None and pred == GOLD[i]:
                correct += 1
        return correct, round(100.0 * correct / N_QUESTIONS, 2)

    # Reuse one DynamicLoopCache across all 5 runs to avoid fragmentation
    shared_cache = DynamicLoopCache(N_QUESTIONS, max_total_len)
    print(f"[CACHE] Allocated DynamicLoopCache(B={N_QUESTIONS}, max_len={max_total_len}) | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    @torch.inference_mode()
    def run_gsm8k_batched(mode_name: str, threshold):
        B = N_QUESTIONS
        shared_cache.load_prompts(list(range(B)))
        pos_rows = torch.tensor([len(prompt_ids_list[i]) for i in range(B)], device=device, dtype=torch.long)
        cur_toks = torch.tensor(prefill_first_tok, device=device, dtype=torch.long)
        gen_tokens = [[prefill_first_tok[i]] for i in range(B)]
        finished = [prefill_first_tok[i] == eos_id for i in range(B)]
        depth_hist = [0, 0, 0, 0]
        # Count ONLY timed decode tokens (excluding the B untimed prefill tokens)
        total_decode_tokens = 0
        gpu_steps = 0

        with PowerSampler(0.05) as ps:
            for _ in range(1, MAX_NEW_TOKENS):
                if all(finished):
                    break
                M = int(pos_rows.max().item()) + 1
                attn_mask = build_attn_mask(pos_rows, M)
                hidden = model.model.embed_tokens(cur_toks[:, None])
                remaining = torch.ones(B, device=device, dtype=torch.float32)
                exited = torch.tensor(finished, device=device, dtype=torch.bool)
                exit_hidden = torch.zeros_like(hidden)
                exit_ut_row = torch.full((B,), K_MAX - 1, device=device, dtype=torch.long)

                for ut in range(K_MAX):
                    ut_rows = torch.full((B,), ut, device=device, dtype=torch.long)
                    shared_cache.set_step_state(ut_rows, pos_rows)
                    hidden, gate = ouro_one_step(hidden, shared_cache, pos_rows, attn_mask)
                    gpu_steps += 1
                    if threshold is None:
                        ex = torch.full((B,), ut == K_MAX - 1, device=device, dtype=torch.bool)
                    else:
                        ex, remaining = exit_decision_rows(gate, remaining, ut_rows, threshold)
                    newly = ex & (~exited)
                    if newly.any():
                        exit_hidden[newly] = hidden[newly]
                        exit_ut_row[newly] = ut
                        exited |= newly
                    if bool(exited.all().item()):
                        break

                if threshold is not None:
                    ex_ut_cpu = exit_ut_row.tolist()
                    rows_by_ut = {0: [], 1: [], 2: []}
                    for i in range(B):
                        if not finished[i]:
                            u_done = ex_ut_cpu[i]
                            depth_hist[u_done] += 1
                            if u_done < K_MAX - 1:
                                rows_by_ut[u_done].append(i)
                    shared_cache.copy_exit_kv_batch(rows_by_ut, pos_rows)
                else:
                    for i in range(B):
                        if not finished[i]:
                            depth_hist[K_MAX - 1] += 1

                logits = model.lm_head(exit_hidden).squeeze(1)
                next_cpu = logits.argmax(dim=-1).tolist()
                for i in range(B):
                    if not finished[i]:
                        tok = next_cpu[i]
                        gen_tokens[i].append(tok)
                        total_decode_tokens += 1
                        pos_rows[i] += 1
                        cur_toks[i] = tok
                        if tok == eos_id or has_stop_string(gen_tokens[i][-12:]):
                            finished[i] = True

        pstat = ps.summary()
        correct, acc_pct = score_gsm8k(gen_tokens)
        total_dec = sum(depth_hist)
        mean_depth = sum((k + 1) * c for k, c in enumerate(depth_hist)) / max(total_dec, 1)
        tok_s = total_decode_tokens / pstat["duration_s"]
        j_per_tok = pstat["energy_joules"] / max(total_decode_tokens, 1)
        return {
            "mode": mode_name,
            "threshold": threshold,
            "n_questions": N_QUESTIONS,
            "correct": correct,
            "accuracy_pct": acc_pct,
            "total_generated_tokens": total_decode_tokens + B,
            "total_decode_tokens": total_decode_tokens,
            "gpu_loop_steps": gpu_steps,
            "depth_hist_k1_to_k4": depth_hist,
            "mean_exit_depth": round(mean_depth, 3),
            "tokens_per_s": round(tok_s, 2),
            "joules_per_token": round(j_per_tok, 5),
            **pstat,
        }

    @torch.inference_mode()
    def run_gsm8k_fscpq(mode_name: str, threshold: float):
        B = N_QUESTIONS
        shared_cache.load_prompts(list(range(B)))
        pos_rows = torch.tensor([len(prompt_ids_list[i]) for i in range(B)], device=device, dtype=torch.long)
        cur_toks = torch.tensor(prefill_first_tok, device=device, dtype=torch.long)
        gen_tokens = [[prefill_first_tok[i]] for i in range(B)]
        finished = [prefill_first_tok[i] == eos_id for i in range(B)]
        gen_count = [1] * B

        slot_ut = torch.zeros(B, device=device, dtype=torch.long)
        slot_hidden = model.model.embed_tokens(cur_toks[:, None])
        slot_rem = torch.ones(B, device=device, dtype=torch.float32)
        depth_hist = [0, 0, 0, 0]
        # Count ONLY timed decode tokens (excluding the B untimed prefill tokens)
        total_decode_tokens = 0
        gpu_steps = 0

        with PowerSampler(0.05) as ps:
            while not all(finished):
                M = int(pos_rows.max().item()) + 1
                attn_mask = build_attn_mask(pos_rows, M)
                shared_cache.set_step_state(slot_ut, pos_rows)
                h_out, gate = ouro_one_step(slot_hidden, shared_cache, pos_rows, attn_mask)
                gpu_steps += 1
                ex, new_rem = exit_decision_rows(gate, slot_rem, slot_ut, threshold)

                ex_cpu = ex.tolist()
                ut_cpu = slot_ut.tolist()

                exited_active = [i for i in range(B) if (not finished[i]) and ex_cpu[i]]
                if exited_active:
                    rows_by_ut = {0: [], 1: [], 2: []}
                    for i in exited_active:
                        u_done = ut_cpu[i]
                        depth_hist[u_done] += 1
                        if u_done < K_MAX - 1:
                            rows_by_ut[u_done].append(i)
                    shared_cache.copy_exit_kv_batch(rows_by_ut, pos_rows)

                    ex_idx = torch.tensor(exited_active, device=device, dtype=torch.long)
                    logits_ex = model.lm_head(h_out[ex_idx]).squeeze(1)
                    next_ex = logits_ex.argmax(dim=-1).tolist()
                    for k_pos, i in enumerate(exited_active):
                        tok = next_ex[k_pos]
                        gen_tokens[i].append(tok)
                        gen_count[i] += 1
                        total_decode_tokens += 1
                        pos_rows[i] += 1
                        cur_toks[i] = tok
                        if tok == eos_id or gen_count[i] >= MAX_NEW_TOKENS or has_stop_string(gen_tokens[i][-12:]):
                            finished[i] = True
                        slot_ut[i] = 0
                        slot_rem[i] = 1.0
                    slot_hidden[ex_idx] = model.model.embed_tokens(cur_toks[ex_idx, None])

                stay_active = [i for i in range(B) if (not finished[i]) and (not ex_cpu[i])]
                if stay_active:
                    st_idx = torch.tensor(stay_active, device=device, dtype=torch.long)
                    slot_hidden[st_idx] = h_out[st_idx]
                    slot_rem[st_idx] = new_rem[st_idx]
                    slot_ut[st_idx] += 1

        pstat = ps.summary()
        correct, acc_pct = score_gsm8k(gen_tokens)
        total_dec = sum(depth_hist)
        mean_depth = sum((k + 1) * c for k, c in enumerate(depth_hist)) / max(total_dec, 1)
        tok_s = total_decode_tokens / pstat["duration_s"]
        j_per_tok = pstat["energy_joules"] / max(total_decode_tokens, 1)
        return {
            "mode": mode_name,
            "threshold": threshold,
            "n_questions": N_QUESTIONS,
            "correct": correct,
            "accuracy_pct": acc_pct,
            "total_generated_tokens": total_decode_tokens + B,
            "total_decode_tokens": total_decode_tokens,
            "gpu_loop_steps": gpu_steps,
            "depth_hist_k1_to_k4": depth_hist,
            "mean_exit_depth": round(mean_depth, 3),
            "tokens_per_s": round(tok_s, 2),
            "joules_per_token": round(j_per_tok, 5),
            **pstat,
        }

    # Untimed decode warmup pass (prevents cold-start bias on the first mode)
    @torch.inference_mode()
    def warmup_decode(n_steps: int = 4):
        B = N_QUESTIONS
        shared_cache.load_prompts(list(range(B)))
        pos_w = torch.tensor([len(prompt_ids_list[i]) for i in range(B)], device=device, dtype=torch.long)
        toks_w = torch.tensor(prefill_first_tok, device=device, dtype=torch.long)
        for _ in range(n_steps):
            M = int(pos_w.max().item()) + 1
            am = build_attn_mask(pos_w, M)
            h = model.model.embed_tokens(toks_w[:, None])
            for ut in range(K_MAX):
                shared_cache.set_step_state(torch.full((B,), ut, device=device, dtype=torch.long), pos_w)
                h, _ = ouro_one_step(h, shared_cache, pos_w, am)
            pos_w += 1
        torch.cuda.synchronize()
        print(f"[WARMUP] Completed {n_steps} untimed decode warmup steps ({n_steps * K_MAX} GPU loop steps).")

    warmup_decode(4)

    print(f"\n[RUN] Live GSM8K adaptive exit gate benchmark on B200 ({N_QUESTIONS} real problems, max_new_tokens={MAX_NEW_TOKENS})...")
    # Rotated mode order (not Static-first) to avoid any residual order bias
    mode_schedule = [
        ("barrier_tau07", lambda: run_gsm8k_batched("Live Adaptive Barrier (tau=0.7)", 0.7)),
        ("fscpq_tau07", lambda: run_gsm8k_fscpq("Live Adaptive FS-CPQ (tau=0.7)", 0.7)),
        ("static_k4", lambda: run_gsm8k_batched("Static K=4", None)),
        ("fscpq_tau05", lambda: run_gsm8k_fscpq("Live Adaptive FS-CPQ (tau=0.5)", 0.5)),
        ("barrier_tau05", lambda: run_gsm8k_batched("Live Adaptive Barrier (tau=0.5)", 0.5)),
    ]
    runs = {}
    for key, fn in mode_schedule:
        r = fn()
        runs[key] = r
        print(
            f"  {r['mode']:34s} | Acc={r['correct']:3d}/{N_QUESTIONS} ({r['accuracy_pct']:5.1f}%) | "
            f"Depth={r['mean_exit_depth']:.3f} {r['depth_hist_k1_to_k4']} | "
            f"{r['tokens_per_s']:7.1f} tok/s ({r['duration_s']:5.1f}s) | "
            f"{r['mean_power_w']:5.1f}W ({r['mean_pct_maxp']:4.1f}% MaxP) | {r['joules_per_token']:.4f} J/tok"
        )

    st = runs["static_k4"]
    comparisons = {}
    for tau_tag in ["tau05", "tau07"]:
        br = runs[f"barrier_{tau_tag}"]
        fs = runs[f"fscpq_{tau_tag}"]
        comparisons[tau_tag] = {
            "fscpq_vs_static_speedup_x": round(fs["tokens_per_s"] / st["tokens_per_s"], 3),
            "fscpq_vs_static_speedup_pct": round(100.0 * (fs["tokens_per_s"] / st["tokens_per_s"] - 1.0), 2),
            "fscpq_vs_barrier_speedup_x": round(fs["tokens_per_s"] / br["tokens_per_s"], 3),
            "fscpq_vs_barrier_speedup_pct": round(100.0 * (fs["tokens_per_s"] / br["tokens_per_s"] - 1.0), 2),
            "fscpq_vs_static_energy_saved_pct": round(100.0 * (1.0 - fs["joules_per_token"] / st["joules_per_token"]), 2),
            "fscpq_vs_barrier_energy_saved_pct": round(100.0 * (1.0 - fs["joules_per_token"] / br["joules_per_token"]), 2),
        }

    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    pynvml.nvmlShutdown()
    wall_s = round(time.perf_counter() - t_wall0, 2)
    print(f"\n[DONE] Priority 2 (B200 Live GSM8K, N={N_QUESTIONS}) completed in {wall_s}s | Peak VRAM={peak_vram_gb} GB.")

    return json.dumps({
        "benchmark": "Priority 2: Live Adaptive Exit Gate on 100 Real GSM8K Math Problems on NVIDIA B200",
        "hardware": {
            "gpu_name": gpu_name,
            "sm_capability": f"sm_{props.major}{props.minor}",
            "vram_gb": vram_gb,
            "peak_vram_gb": peak_vram_gb,
            "power_limit_w": power_limit_w,
            "idle_power_w": idle_w,
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
            "driver_version": driver_ver,
            "transformers_version": str(transformers.__version__),
        },
        "model": {
            "model_id": MODEL_ID,
            "dtype": "bfloat16",
            "parameters": n_params,
            "K_max": K_MAX,
        },
        "dataset": {
            "name": "openai/gsm8k (test 0..99, 2-shot CoT greedy)",
            "n_questions": N_QUESTIONS,
            "max_new_tokens": MAX_NEW_TOKENS,
        },
        "runtime_s": wall_s,
        "runs": runs,
        "comparisons": comparisons,
    }, indent=2)


@app.local_entrypoint()
def main():
    out_str = run_p2_b200_gsm8k.remote()
    out_path = Path("/workspace/modal-bench/b200_live_gsm8k_adaptive.json")
    out_path.write_text(out_str)
    print(f"Saved {out_path}")
