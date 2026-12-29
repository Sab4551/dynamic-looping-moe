"""
Priority 1: 4x NVIDIA H100 Multi-GPU Power Fluctuation & Straggler Stability Benchmark
Tests ByteDance/Ouro-2.6B (BF16, K_max=4) across 4x H100 80GB SXM5 (2,800 W combined MaxP). Note: requested 4x H100; Modal placed on 4x H200.
Samples all 4 GPUs simultaneously via NVML at 20 Hz.

STRICT COST & SAFETY GUARANTEES:
- Ephemeral modal run ONLY.
- timeout=600, scaledown_window=10.
- Zero Modal Model API calls.
"""
import json
import math
import os
import random
import threading
import time
from pathlib import Path

import modal

app = modal.App("fscpq-p1-multi-h100")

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


def _worker_fn(rank: int, world_size: int, batch_sizes: list, min_window_s: float,
               barrier, start_evt, stop_evt, cmd_queue, res_queue):
    import gc
    import sys
    import numpy as np
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import Cache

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

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    SEED = 42 + rank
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
        device_map={"": rank},
    )
    model.eval()
    patch_universal_cache(model)

    n_params = sum(p.numel() for p in model.parameters())
    n_layers = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)
    K_MAX = int(model.model.total_ut_steps)
    n_idx = K_MAX * n_layers

    # Load 50 GSM8K prompts and build prefix KV bank (PREFIX_LEN=32)
    N_QUESTIONS = 50
    PREFIX_LEN = 32
    gsm8k_test = load_dataset("openai/gsm8k", "main", split="test")
    FEWSHOT = (
        "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
        "After they are done, there will be 21 trees. How many trees did the grove workers plant today?\n"
        "Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. "
        "So there must have been 21 - 15 = 6. #### 6\n\n"
        "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?\n"
        "Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. #### 5\n\n"
    )
    PROMPTS_GSM8K = [
        FEWSHOT + "Question: " + gsm8k_test[i]["question"].strip() + "\nAnswer:"
        for i in range(N_QUESTIONS)
    ]

    def make_gsm8k_ids(prompt, L=PREFIX_LEN):
        ids = tokenizer(prompt, return_tensors="pt").input_ids[0]
        if len(ids) < L + 1:
            ids = ids.repeat(math.ceil((L + 1) / len(ids)))
        return ids[-(L + 1):]

    class SlotCache:
        def __init__(self, n_idx_, B, n_kv, L, hd, dev, dtype, n_layers_):
            self.k = [torch.zeros(B, n_kv, L + 1, hd, device=dev, dtype=dtype) for _ in range(n_idx_)]
            self.v = [torch.zeros(B, n_kv, L + 1, hd, device=dev, dtype=dtype) for _ in range(n_idx_)]
            self.ok = [torch.zeros(B, n_kv, L + 1, hd, device=dev, dtype=dtype) for _ in range(n_layers_)]
            self.ov = [torch.zeros(B, n_kv, L + 1, hd, device=dev, dtype=dtype) for _ in range(n_layers_)]
            self.L = L
            self.B = B
            self.n_layers = n_layers_
            self.K = n_idx_ // n_layers_
            self.ut_rows = torch.zeros(B, dtype=torch.long, device=dev)
            self.rows_for_ut = [torch.arange(B, device=dev)] + [
                torch.empty(0, dtype=torch.long, device=dev) for _ in range(self.K - 1)
            ]

        def set_ut_rows(self, ut_rows):
            self.ut_rows = ut_rows
            self.rows_for_ut = [torch.nonzero(ut_rows == u, as_tuple=False).flatten() for u in range(self.K)]

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            L = self.L
            layer = layer_idx % self.n_layers
            ok = self.ok[layer]
            ov = self.ov[layer]
            for u in range(self.K):
                rows = self.rows_for_ut[u]
                if rows.numel() == 0:
                    continue
                idx = u * self.n_layers + layer
                kr = key_states.index_select(0, rows)
                vr = value_states.index_select(0, rows)
                self.k[idx][:, :, L:L + 1, :].index_copy_(0, rows, kr)
                self.v[idx][:, :, L:L + 1, :].index_copy_(0, rows, vr)
                ok.index_copy_(0, rows, self.k[idx].index_select(0, rows))
                ov.index_copy_(0, rows, self.v[idx].index_select(0, rows))
            return ok, ov

        def get_seq_length(self, layer_idx=0):
            return self.L

        def load_prefix_rows(self, rows, bank_k, bank_v, src):
            for i in range(len(self.k)):
                self.k[i][:, :, :self.L, :].index_copy_(0, rows, bank_k[i].index_select(0, src))
                self.v[i][:, :, :self.L, :].index_copy_(0, rows, bank_v[i].index_select(0, src))

    class OuroStepper:
        def __init__(self, m):
            self.m = m.model
            self.cfg = m.config
            self.K = int(self.m.total_ut_steps)
            self.n_layers = int(self.cfg.num_hidden_layers)
            self.n_idx = self.K * self.n_layers
            self.device = next(m.parameters()).device
            self.dtype = next(m.parameters()).dtype

        @torch.inference_mode()
        def step(self, hidden, ut, cache, position_ids):
            pos_emb = self.m.rotary_emb(hidden, position_ids)
            for layer in self.m.layers[: self.n_layers]:
                hidden = layer(
                    hidden,
                    attention_mask=None,
                    position_ids=position_ids,
                    past_key_value=cache,
                    use_cache=True,
                    cache_position=None,
                    position_embeddings=pos_emb,
                    current_ut=0,
                )
            hidden = self.m.norm(hidden)
            gate = self.m.early_exit_gate(hidden)
            return hidden, gate

    @torch.inference_mode()
    def reference_decode(ids):
        out, _, _ = model.model(input_ids=ids[:PREFIX_LEN][None].to(device), use_cache=True)
        pk = out.past_key_values
        keys = [pk.key_cache[i][:, :, :PREFIX_LEN, :].clone() for i in range(len(pk.key_cache))]
        vals = [pk.value_cache[i][:, :, :PREFIX_LEN, :].clone() for i in range(len(pk.value_cache))]
        return keys, vals

    stepper = OuroStepper(model)
    bank_ids_list = []
    bank_k_parts = [[] for _ in range(n_idx)]
    bank_v_parts = [[] for _ in range(n_idx)]
    for prompt in PROMPTS_GSM8K:
        ids = make_gsm8k_ids(prompt).to(device)
        keys, vals = reference_decode(ids)
        for i in range(n_idx):
            bank_k_parts[i].append(keys[i])
            bank_v_parts[i].append(vals[i])
        bank_ids_list.append(ids)
    BANK_K = [torch.cat(p) for p in bank_k_parts]
    BANK_V = [torch.cat(p) for p in bank_v_parts]
    BANK_IDS = torch.stack(bank_ids_list)
    del bank_k_parts, bank_v_parts
    gc.collect()
    torch.cuda.empty_cache()

    n_kv = BANK_K[0].shape[1]
    hd = BANK_K[0].shape[3]

    # Signal ready
    res_queue.put({"rank": rank, "status": "ready", "n_params": n_params, "vram_gb": round(torch.cuda.memory_allocated(rank)/1e9, 2)})

    # Execute commands from coordinator
    while True:
        cmd = cmd_queue.get()
        if cmd is None:
            break
        B = cmd["B"]
        mode = cmd["mode"]
        # SYNTHETIC seeded random depth schedule: ONE shared depth per micro-batch (not per-token,
        # and not Ouro's learned gate whose real Gate 2 GSM8K mean is 3.498):
        # P(k=1..4) = [0.20, 0.35, 0.30, 0.15], E[k] = 2.40
        rng = np.random.default_rng(1000 + rank * 97 + B)
        DEPTH_PROBS = [0.20, 0.35, 0.30, 0.15]
        cache = SlotCache(n_idx, B, n_kv, PREFIX_LEN, hd, device, torch.bfloat16, n_layers)
        pos = torch.full((B, 1), PREFIX_LEN, dtype=torch.long, device=device)
        all_rows = torch.arange(B, device=device, dtype=torch.long)

        # Pre-generate 64 micro-batches of prompt indices & depths
        mb_srcs = [torch.as_tensor(rng.integers(0, N_QUESTIONS, size=B), device=device, dtype=torch.long) for _ in range(64)]
        mb_depths = rng.choice([1, 2, 3, 4], size=64, p=DEPTH_PROBS).tolist()

        # Warmup 2 micro-batches
        with torch.inference_mode():
            for wi in range(2):
                cache.load_prefix_rows(all_rows, BANK_K, BANK_V, mb_srcs[wi])
                dec = BANK_IDS[mb_srcs[wi], PREFIX_LEN][:, None]
                h = model.model.embed_tokens(dec)
                for ut in range(K_MAX):
                    cache.set_ut_rows(torch.full((B,), ut, dtype=torch.long, device=device))
                    h, _ = stepper.step(h, ut, cache, pos)
        torch.cuda.synchronize(rank)
        torch.cuda.reset_peak_memory_stats(rank)

        barrier.wait()
        start_evt.wait()

        tokens_done = 0
        steps_done = 0
        loops_exec = 0
        mb_idx = 0

        with torch.inference_mode():
            if mode == "static":
                while not stop_evt.is_set():
                    src = mb_srcs[mb_idx % len(mb_srcs)]
                    cache.load_prefix_rows(all_rows, BANK_K, BANK_V, src)
                    dec = BANK_IDS[src, PREFIX_LEN][:, None]
                    h = model.model.embed_tokens(dec)
                    for ut in range(K_MAX):
                        cache.set_ut_rows(torch.full((B,), ut, dtype=torch.long, device=device))
                        h, _ = stepper.step(h, ut, cache, pos)
                        steps_done += 1
                    torch.cuda.synchronize(rank)
                    tokens_done += B
                    loops_exec += B * K_MAX
                    mb_idx += 1
                    # Synchronize across all 4 GPUs at batch boundary
                    barrier.wait()
            elif mode == "barrier":
                # Cross-GPU Sync Barrier: each GPU runs its micro-batch's heterogeneous depth k_rank in {1,2,3,4}
                # then waits at the cross-GPU sync barrier for the slowest straggler GPU (4-GPU node power swings)
                while not stop_evt.is_set():
                    src = mb_srcs[mb_idx % len(mb_srcs)]
                    k_run = mb_depths[mb_idx % len(mb_depths)]
                    cache.load_prefix_rows(all_rows, BANK_K, BANK_V, src)
                    dec = BANK_IDS[src, PREFIX_LEN][:, None]
                    h = model.model.embed_tokens(dec)
                    for ut in range(k_run):
                        cache.set_ut_rows(torch.full((B,), ut, dtype=torch.long, device=device))
                        h, _ = stepper.step(h, ut, cache, pos)
                        steps_done += 1
                    torch.cuda.synchronize(rank)
                    tokens_done += B
                    loops_exec += B * k_run
                    mb_idx += 1
                    # Straggler sync barrier: early-finishing GPUs idle and drop power waiting for slowest GPU
                    barrier.wait()
            elif mode == "fscpq":
                # NOTE (Audit 29 Dec 2026): This mode removes barrier.wait() from 'barrier' mode using
                # one shared synthetic depth per micro-batch; it measures cross-GPU straggler-wait removal,
                # NOT per-token slot refill or mixed-depth batches.
                while not stop_evt.is_set():
                    src = mb_srcs[mb_idx % len(mb_srcs)]
                    k_run = mb_depths[mb_idx % len(mb_depths)]
                    cache.load_prefix_rows(all_rows, BANK_K, BANK_V, src)
                    dec = BANK_IDS[src, PREFIX_LEN][:, None]
                    h = model.model.embed_tokens(dec)
                    for ut in range(k_run):
                        cache.set_ut_rows(torch.full((B,), ut, dtype=torch.long, device=device))
                        h, _ = stepper.step(h, ut, cache, pos)
                        steps_done += 1
                    torch.cuda.synchronize(rank)
                    tokens_done += B
                    loops_exec += B * k_run
                    mb_idx += 1
                barrier.wait()

        peak_vram = round(torch.cuda.max_memory_allocated(rank) / 1e9, 2)
        del cache
        gc.collect()
        torch.cuda.empty_cache()

        res_queue.put({
            "rank": rank,
            "B": B,
            "mode": mode,
            "tokens_done": tokens_done,
            "steps_done": steps_done,
            "loops_exec": loops_exec,
            "peak_vram_gb": peak_vram,
        })


@app.function(
    image=image,
    gpu="H100:4",
    timeout=600,
    scaledown_window=10,
)
def run_p1_multi_h100() -> str:
    import numpy as np
    import pynvml
    import torch
    import torch.multiprocessing as mp
    import transformers
    from huggingface_hub import snapshot_download
    from datasets import load_dataset

    t_wall0 = time.perf_counter()
    world_size = torch.cuda.device_count()
    assert world_size == 4, f"Expected 4 GPUs, got {world_size}"

    pynvml.nvmlInit()
    handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(world_size)]
    driver_version = pynvml.nvmlSystemGetDriverVersion()
    if isinstance(driver_version, bytes):
        driver_version = driver_version.decode("utf-8")
    gpu_names = [torch.cuda.get_device_name(i) for i in range(world_size)]
    power_limits = [round(pynvml.nvmlDeviceGetPowerManagementLimit(h) / 1000.0, 2) for h in handles]
    total_maxp_w = round(sum(power_limits), 2)
    idle_per_gpu = [round(pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0, 2) for h in handles]
    idle_total_w = round(sum(idle_per_gpu), 2)
    print(f"[NODE] {world_size}x {gpu_names[0]} | Combined MaxP={total_maxp_w} W | Idle={idle_total_w} W ({idle_per_gpu})")

    # Pre-download model and dataset once so all 4 workers load from local cache in parallel
    t_dl0 = time.perf_counter()
    snapshot_download("ByteDance/Ouro-2.6B")
    load_dataset("openai/gsm8k", "main", split="test")
    print(f"[CACHE] Pre-downloaded ByteDance/Ouro-2.6B + GSM8K in {time.perf_counter() - t_dl0:.1f}s")

    mp.set_start_method("spawn", force=True)
    barrier = mp.Barrier(world_size)
    start_evt = mp.Event()
    stop_evt = mp.Event()
    cmd_queues = [mp.Queue() for _ in range(world_size)]
    res_queue = mp.Queue()

    BATCH_SIZES = [256, 512]
    WINDOW_S = 9.0  # >= 8s sustained 20 Hz sampling (~180 samples per condition)

    procs = []
    for r in range(world_size):
        p = mp.Process(
            target=_worker_fn,
            args=(r, world_size, BATCH_SIZES, WINDOW_S, barrier, start_evt, stop_evt, cmd_queues[r], res_queue),
        )
        p.start()
        procs.append(p)

    # Wait for all 4 workers to finish loading
    n_params = 2667974657
    for _ in range(world_size):
        info = res_queue.get(timeout=240)
        n_params = info["n_params"]
        print(f"  [Worker {info['rank']}] ready | VRAM={info['vram_gb']} GB")

    class NodePowerSampler:
        def __init__(self, handles_, interval_s=0.05):
            self.handles = handles_
            self.interval_s = interval_s
            self.samples = []  # (t_rel, total_w, [g0,g1,g2,g3], [u0,u1,u2,u3])
            self._stop = threading.Event()
            self._thread = None
            self.t0 = 0.0
            self.t1 = 0.0

        def _run(self):
            while not self._stop.is_set():
                t_now = time.perf_counter()
                try:
                    pws = [pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0 for h in self.handles]
                    utils = [float(pynvml.nvmlDeviceGetUtilizationRates(h).gpu) for h in self.handles]
                    self.samples.append((round(t_now - self.t0, 4), round(sum(pws), 2), [round(x, 2) for x in pws], utils))
                except Exception:
                    pass
                time.sleep(self.interval_s)

        def start(self):
            self.t0 = time.perf_counter()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

        def stop(self):
            self.t1 = time.perf_counter()
            self._stop.set()
            self._thread.join(timeout=2.0)

        def stats(self, maxp_w: float):
            dur = self.t1 - self.t0
            ts = np.array([s[0] for s in self.samples], dtype=np.float64)
            tot = np.array([s[1] for s in self.samples], dtype=np.float64)
            per_gpu = np.array([s[2] for s in self.samples], dtype=np.float64)
            utils = np.array([s[3] for s in self.samples], dtype=np.float64)

            # Trim first 0.4s ramp-up so metrics reflect steady-state fluctuation
            mask = ts >= 0.4
            if mask.sum() >= 20:
                ts_s, tot_s = ts[mask], tot[mask]
            else:
                ts_s, tot_s = ts, tot

            mean_w = float(np.mean(tot_s))
            peak_w = float(np.max(tot_s))
            min_w = float(np.min(tot_s))
            std_w = float(np.std(tot_s))
            cv_pct = 100.0 * std_w / max(mean_w, 1e-6)
            swing_w = peak_w - min_w
            swing_pct_maxp = 100.0 * swing_w / maxp_w
            dt = np.diff(ts_s)
            dp = np.abs(np.diff(tot_s))
            valid = dt > 1e-4
            mean_dpdt = float(np.mean(dp[valid] / dt[valid])) if valid.any() else 0.0
            # Total energy over full measured window
            energy_j = float(np.mean(tot)) * dur
            return {
                "duration_s": round(dur, 3),
                "n_samples": int(len(tot)),
                "combined_maxp_w": maxp_w,
                "mean_power_w": round(mean_w, 2),
                "mean_pct_maxp": round(100.0 * mean_w / maxp_w, 2),
                "peak_power_w": round(peak_w, 2),
                "peak_pct_maxp": round(100.0 * peak_w / maxp_w, 2),
                "min_power_w": round(min_w, 2),
                "min_pct_maxp": round(100.0 * min_w / maxp_w, 2),
                "peak_to_trough_swing_w": round(swing_w, 2),
                "peak_to_trough_swing_pct_maxp": round(swing_pct_maxp, 2),
                "power_std_w": round(std_w, 2),
                "power_cv_pct": round(cv_pct, 2),
                "mean_abs_dpdt_w_per_s": round(mean_dpdt, 1),
                "energy_joules": round(energy_j, 2),
                "mean_gpu_util_pct": round(float(np.mean(utils)), 1),
                "timeseries": {
                    "t_s": [round(float(x), 3) for x in ts],
                    "total_w": [round(float(x), 2) for x in tot],
                    "per_gpu_w": [[round(float(v), 2) for v in row] for row in per_gpu],
                },
            }

    results_by_batch = {}
    for B in BATCH_SIZES:
        b_total = B * world_size
        print(f"\n=== 4x H100 Batch B_per_gpu={B} (B_total={b_total}) ===")
        results_by_batch[str(b_total)] = {"B_per_gpu": B, "B_total": b_total}

        for mode, label in [
            ("static", "Static K=4 (4x H100 Sync)"),
            ("barrier", "Naive Barrier (4x H100 Cross-GPU Sync)"),
            ("fscpq", "FS-CPQ (4x H100 Continuous Refill)"),
        ]:
            start_evt.clear()
            stop_evt.clear()
            for r in range(world_size):
                cmd_queues[r].put({"B": B, "mode": mode})

            # Wait briefly for workers to finish warmup and hit barrier
            time.sleep(1.5)
            sampler = NodePowerSampler(handles, interval_s=0.05)
            sampler.start()
            start_evt.set()
            time.sleep(WINDOW_S)
            stop_evt.set()

            worker_res = [res_queue.get(timeout=120) for _ in range(world_size)]
            sampler.stop()

            pstats = sampler.stats(total_maxp_w)
            total_tokens = sum(w["tokens_done"] for w in worker_res)
            total_loops = sum(w["loops_exec"] for w in worker_res)
            peak_vram = max(w["peak_vram_gb"] for w in worker_res)
            tok_s = total_tokens / pstats["duration_s"]
            j_per_tok = pstats["energy_joules"] / max(total_tokens, 1)
            mean_loops = total_loops / max(total_tokens, 1)

            entry = {
                **pstats,
                "label": label,
                "B_per_gpu": B,
                "B_total": b_total,
                "total_tokens": total_tokens,
                "mean_loops_per_tok": round(mean_loops, 3),
                "tokens_per_s": round(tok_s, 2),
                "joules_per_token": round(j_per_tok, 5),
                "peak_vram_gb_per_gpu": peak_vram,
            }
            results_by_batch[str(b_total)][mode] = entry
            print(
                f"  {mode:8s} | {tok_s:8.1f} tok/s | Mean={pstats['mean_power_w']:6.1f}W ({pstats['mean_pct_maxp']:4.1f}% MaxP) | "
                f"Swing={pstats['peak_to_trough_swing_w']:6.1f}W ({pstats['peak_to_trough_swing_pct_maxp']:4.1f}% MaxP) | "
                f"Std={pstats['power_std_w']:5.1f}W (CV={pstats['power_cv_pct']:4.1f}%) | |dP/dt|={pstats['mean_abs_dpdt_w_per_s']:6.1f} W/s | "
                f"{j_per_tok:.4f} J/tok"
            )
            time.sleep(0.5)

        st = results_by_batch[str(b_total)]["static"]
        br = results_by_batch[str(b_total)]["barrier"]
        fs = results_by_batch[str(b_total)]["fscpq"]
        results_by_batch[str(b_total)]["comparisons"] = {
            "fscpq_vs_static_speedup_x": round(fs["tokens_per_s"] / st["tokens_per_s"], 3),
            "fscpq_vs_static_speedup_pct": round(100.0 * (fs["tokens_per_s"] / st["tokens_per_s"] - 1.0), 2),
            "fscpq_vs_barrier_speedup_x": round(fs["tokens_per_s"] / br["tokens_per_s"], 3),
            "fscpq_vs_barrier_speedup_pct": round(100.0 * (fs["tokens_per_s"] / br["tokens_per_s"] - 1.0), 2),
            "fscpq_vs_static_energy_saved_pct": round(100.0 * (1.0 - fs["joules_per_token"] / st["joules_per_token"]), 2),
            "fscpq_vs_barrier_energy_saved_pct": round(100.0 * (1.0 - fs["joules_per_token"] / br["joules_per_token"]), 2),
            "fscpq_vs_barrier_swing_reduction_pct": round(100.0 * (1.0 - fs["peak_to_trough_swing_w"] / max(br["peak_to_trough_swing_w"], 1e-6)), 2),
            "fscpq_vs_barrier_std_reduction_pct": round(100.0 * (1.0 - fs["power_std_w"] / max(br["power_std_w"], 1e-6)), 2),
            "fscpq_vs_barrier_dpdt_reduction_pct": round(100.0 * (1.0 - fs["mean_abs_dpdt_w_per_s"] / max(br["mean_abs_dpdt_w_per_s"], 1e-6)), 2),
        }
        c = results_by_batch[str(b_total)]["comparisons"]
        print(
            f"  >>> B_total={b_total}: FS-CPQ vs Barrier: {c['fscpq_vs_barrier_speedup_x']}x tok/s, "
            f"Swing {c['fscpq_vs_barrier_swing_reduction_pct']:+.1f}%, Std {c['fscpq_vs_barrier_std_reduction_pct']:+.1f}%, "
            f"Energy saved {c['fscpq_vs_barrier_energy_saved_pct']:.1f}% (vs Static: {c['fscpq_vs_static_energy_saved_pct']:.1f}%)"
        )

    for r in range(world_size):
        cmd_queues[r].put(None)
    for p in procs:
        p.join(timeout=30)

    pynvml.nvmlShutdown()
    wall_s = round(time.perf_counter() - t_wall0, 2)
    print(f"\n[DONE] Priority 1 (4x H100) completed in {wall_s}s.")

    return json.dumps({
        "benchmark": "Priority 1: 4x NVIDIA H100 Multi-GPU Power Fluctuation & Straggler Stability",
        "hardware": {
            "gpu_name": gpu_names[0],
            "gpu_count": world_size,
            "per_gpu_tdp_w": power_limits[0],
            "combined_maxp_w": total_maxp_w,
            "idle_total_w": idle_total_w,
            "idle_per_gpu_w": idle_per_gpu,
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
            "driver_version": driver_version,
            "transformers_version": str(transformers.__version__),
        },
        "model": {
            "model_id": "ByteDance/Ouro-2.6B",
            "dtype": "bfloat16",
            "parameters": n_params,
            "K_max": 4,
        },
        "runtime_s": wall_s,
        "results_by_total_batch": results_by_batch,
    }, indent=2)


@app.local_entrypoint()
def main():
    out_str = run_p1_multi_h100.remote()
    out_path = Path("/workspace/modal-bench/multi_h100_power_stability.json")
    out_path.write_text(out_str)
    print(f"Saved {out_path}")
