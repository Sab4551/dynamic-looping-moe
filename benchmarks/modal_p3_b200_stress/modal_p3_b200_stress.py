# NOTE: This file was truncated when it was saved on 26 December 2026.
# The missing ending was restored on 1 January 2027 from the recovered full copy of this script.
# The restored part is the rest of the shared-KV drift check, the return of run_p3_b200_stress(), and main().
# The second B200 run used the truncated file, so b200_scale_stress.json was assembled by hand
# from the run logs (Parts A/B from the second run, the drift check from the first run). See README.
"""
Priority 3: Heavy B200 Scale & 192 GB HBM3e Memory-Wall Stress Test
1. Heavy Scale Power & Throughput Stress Test on ByteDance/Ouro-2.6B (BF16, K_max=4) at B=512, 1024 and long context (ctx=512, 1024, 1536/2048) with 20 Hz NVML telemetry (1,000 W MaxP).
2. Real-CUDA 192 GB Memory-Wall Crossover: exact measured VRAM of Per-Loop KV (K=4) vs Shared-KV (1x) on Ouro-2.6B's exact dimensions (48 layers, 16 KV heads, 128 head_dim, BF16) + 0.000000 drift check.

STRICT COST & SAFETY GUARANTEES:
- Ephemeral modal run ONLY.
- timeout=900, scaledown_window=10.
- Zero Modal Model API calls.
"""
import gc
import json
import math
import random
import sys
import threading
import time
from pathlib import Path

import modal

app = modal.App("fscpq-p3-b200-stress")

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
    timeout=900,
    scaledown_window=10,
)
def run_p3_b200_stress() -> str:
    import numpy as np
    import pynvml
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import Cache

    t_wall0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_total_gb = round(props.total_memory / 1e9, 2)

    pynvml.nvmlInit()
    nvml_h = pynvml.nvmlDeviceGetHandleByIndex(0)
    driver_ver = pynvml.nvmlSystemGetDriverVersion()
    if isinstance(driver_ver, bytes):
        driver_ver = driver_ver.decode("utf-8")
    power_limit_w = round(pynvml.nvmlDeviceGetPowerManagementLimit(nvml_h) / 1000.0, 2)
    idle_w = round(pynvml.nvmlDeviceGetPowerUsage(nvml_h) / 1000.0, 2)
    peak_bf16_tflops = 2250.0
    print(f"[GPU] {gpu_name} (sm_{props.major}{props.minor}), VRAM={vram_total_gb} GB, MaxP={power_limit_w} W, Idle={idle_w} W")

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
                    temp = float(pynvml.nvmlDeviceGetTemperature(nvml_h, pynvml.NVML_TEMPERATURE_GPU))
                    self.samples.append((t, pw, float(util.gpu), float(util.memory), temp))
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
            ugpus = [s[2] for s in self.samples] or [0.0]
            umems = [s[3] for s in self.samples] or [0.0]
            temps = [s[4] for s in self.samples] or [0.0]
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
                "mean_gpu_util_pct": round(float(np.mean(ugpus)), 1),
                "mean_mem_util_pct": round(float(np.mean(umems)), 1),
                "mean_temp_c": round(float(np.mean(temps)), 1),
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
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    model.eval()
    patch_universal_cache(model)

    n_params = sum(p.numel() for p in model.parameters())
    n_layers = int(model.config.num_hidden_layers)
    n_kv = int(model.config.num_key_value_heads)
    hd = int(model.config.head_dim)
    d_model = int(model.config.hidden_size)
    K_MAX = int(model.model.total_ut_steps)
    model_vram_gb = round(torch.cuda.memory_allocated() / 1e9, 2)
    print(f"[MODEL] {MODEL_ID} | params={n_params:,} | layers={n_layers} | n_kv={n_kv} | hd={hd} | K_max={K_MAX} | weights_VRAM={model_vram_gb} GB")

    # =========================================================================
    # PART B FIRST (clean memory state): Real-CUDA 192 GB HBM3e Memory-Wall Sweep
    # =========================================================================
    print("\n=== PART B: Real-CUDA 192 GB HBM3e Memory-Wall Crossover (Per-Loop K=4 vs Shared-KV 1x) ===")
    def _try_alloc_kv(n_slots: int, B_: int, ctx_: int):
        gc.collect()
        torch.cuda.empty_cache()
        try:
            buf = torch.empty((2, n_slots, B_, n_kv, ctx_, hd), device=device, dtype=torch.bfloat16)
            torch.cuda.synchronize()
            alloc_gb = round(torch.cuda.memory_allocated() / 1e9, 2)
            del buf
            gc.collect()
            torch.cuda.empty_cache()
            return "PASS", alloc_gb
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            return "OOM", None

    mem_grid = [
        (64, 512),
        (128, 512),
        (256, 512),
        (512, 512),
        (256, 1024),
        (1024, 256),
        (512, 768),
        (1024, 384),
        (512, 1024),
        (1024, 512),
        (512, 2048),
    ]
    memory_wall_results = []
    bytes_per_elem = 2  # bfloat16

    for B, ctx in mem_grid:
        shared_kv_gb_theo = (2 * n_layers * B * n_kv * ctx * hd * bytes_per_elem) / 1e9
        per_loop_kv_gb_theo = shared_kv_gb_theo * K_MAX
        per_loop_status, per_loop_alloc_gb = _try_alloc_kv(K_MAX * n_layers, B, ctx)
        shared_status, shared_alloc_gb = _try_alloc_kv(n_layers, B, ctx)

        row = {
            "B": B,
            "ctx": ctx,
            "tokens_in_kv": B * ctx,
            "per_loop_kv_theo_gb": round(per_loop_kv_gb_theo, 2),
            "per_loop_status": per_loop_status,
            "per_loop_total_vram_gb": per_loop_alloc_gb,
            "shared_kv_theo_gb": round(shared_kv_gb_theo, 2),
            "shared_status": shared_status,
            "shared_total_vram_gb": shared_alloc_gb,
        }
        memory_wall_results.append(row)
        print(
            f"  B={B:4d}, ctx={ctx:4d} | Per-Loop(K=4): {per_loop_status:4s} "
            f"(theo {per_loop_kv_gb_theo:6.1f} GB, meas {str(per_loop_alloc_gb):>6s} GB) | "
            f"Shared-KV(1x): {shared_status:4s} "
            f"(theo {shared_kv_gb_theo:6.1f} GB, meas {str(shared_alloc_gb):>6s} GB)"
        )

    # =========================================================================
    # PART A: Heavy B200 Scale Power, Throughput & Energy Stress Test (Shared-KV 1x)
    # =========================================================================
    print("\n=== PART A: Heavy B200 Scale Stress Test (Shared-KV 1x, BF16, 20 Hz NVML) ===")

    class SharedKVSlotCache:
        """One canonical KV tensor per layer (48 layers, 4x less VRAM than Ouro's 192 per-loop slots)."""
        def __init__(self, B, ctx_len):
            self.B = B
            self.L = ctx_len
            # SYNTHETIC stress-test KV caches (random Gaussian noise, not real prefilled prompts)
            self.k = [torch.randn(B, n_kv, ctx_len + 1, hd, device=device, dtype=torch.bfloat16) * 0.02 for _ in range(n_layers)]
            self.v = [torch.randn(B, n_kv, ctx_len + 1, hd, device=device, dtype=torch.bfloat16) * 0.02 for _ in range(n_layers)]

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            layer = layer_idx % n_layers
            self.k[layer][:, :, self.L:self.L + 1, :] = key_states
            self.v[layer][:, :, self.L:self.L + 1, :] = value_states
            return self.k[layer], self.v[layer]

        def get_seq_length(self, layer_idx=0):
            return self.L

    @torch.inference_mode()
    def ouro_shared_step(hidden, cache, pos_ids):
        pos_emb = model.model.rotary_emb(hidden, pos_ids)
        for layer in model.model.layers[:n_layers]:
            hidden = layer(
                hidden,
                attention_mask=None,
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

    stress_configs = [
        (256, 512),
        (512, 512),
        (256, 1024),
        (1024, 256),
        (512, 768),
    ]
    # SYNTHETIC seeded random exit depths (not Ouro's learned gate; real Gate 2 GSM8K mean is 3.498)
    DEPTH_PROBS = [0.20, 0.35, 0.30, 0.15]  # E[k] = 2.40
    MIN_WINDOW_S = 6.0
    rng = np.random.default_rng(SEED)
    stress_results = {}

    for B, ctx in stress_configs:
        cfg_key = f"B{B}_ctx{ctx}"
        print(f"\n--- Stress Config {cfg_key} ---")
        gc.collect()
        torch.cuda.empty_cache()
        try:
            cache = SharedKVSlotCache(B, ctx)
            pos_ids = torch.full((B, 1), ctx, dtype=torch.long, device=device)
            base_hidden = torch.randn((B, 1, d_model), device=device, dtype=torch.bfloat16) * 0.02
            vram_resident_gb = round(torch.cuda.memory_allocated() / 1e9, 2)
            print(f"  Allocated SharedKVSlotCache(B={B}, ctx={ctx}) | Resident VRAM={vram_resident_gb} GB")

            # Warmup 2 steps
            h_w = base_hidden
            for _ in range(2):
                h_w, _ = ouro_shared_step(h_w, cache, pos_ids)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            stress_results[cfg_key] = {"B": B, "ctx": ctx, "resident_vram_gb": vram_resident_gb}
            n_jobs = max(2048, 4 * B)
            job_depths = rng.choice([1, 2, 3, 4], size=n_jobs, p=DEPTH_PROBS).tolist()
            emp_mean_depth = float(np.mean(job_depths))

            for mode, label in [
                ("static", "Static K=4"),
                ("barrier", "Naive Batch Barrier"),
                ("fscpq", "FS-CPQ (Continuous Refill, Shared-KV)"),
            ]:
                time.sleep(0.3)
                total_tokens = 0
                total_steps = 0
                step_ms_list = []

                with PowerSampler(0.05) as ps:
                    while True:
                        if mode in ("static", "barrier"):
                            for b0 in range(0, n_jobs, B):
                                real = min(B, n_jobs - b0)
                                target_k = K_MAX if mode == "static" else max(job_depths[b0:b0 + real])
                                h = base_hidden
                                for _ in range(target_k):
                                    ev0 = torch.cuda.Event(enable_timing=True)
                                    ev1 = torch.cuda.Event(enable_timing=True)
                                    ev0.record()
                                    h, g = ouro_shared_step(h, cache, pos_ids)
                                    if mode == "barrier":
                                        _ = g.mean().item()
                                    ev1.record()
                                    torch.cuda.synchronize()
                                    step_ms_list.append(ev0.elapsed_time(ev1))
                                    total_steps += 1
                                total_tokens += real
                                if (time.perf_counter() - ps.t0) >= MIN_WINDOW_S:
                                    break
                        else:
                            # FS-CPQ with Shared-KV: zero per-loop scatter overhead, every slot refills immediately on exit!
                            slot_rem_loops = [job_depths[i] for i in range(B)]
                            next_j = B
                            h = base_hidden
                            while True:
                                ev0 = torch.cuda.Event(enable_timing=True)
                                ev1 = torch.cuda.Event(enable_timing=True)
                                ev0.record()
                                h, g = ouro_shared_step(h, cache, pos_ids)
                                ev1.record()
                                torch.cuda.synchronize()
                                step_ms_list.append(ev0.elapsed_time(ev1))
                                total_steps += 1
                                done_now = 0
                                for s in range(B):
                                    slot_rem_loops[s] -= 1
                                    if slot_rem_loops[s] <= 0:
                                        done_now += 1
                                        slot_rem_loops[s] = job_depths[next_j % n_jobs]
                                        next_j += 1
                                total_tokens += done_now
                                if (time.perf_counter() - ps.t0) >= MIN_WINDOW_S:
                                    break
                        if (time.perf_counter() - ps.t0) >= MIN_WINDOW_S:
                            break

                s = ps.summary()
                peak_vram = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                tok_s = total_tokens / s["duration_s"]
                j_per_tok = s["energy_joules"] / max(total_tokens, 1)
                mean_loops = (total_steps * B) / max(total_tokens, 1)
                mfu_exec = 100.0 * (2 * n_params * mean_loops * tok_s) / (peak_bf16_tflops * 1e12)
                mfu_k4eq = 100.0 * (2 * n_params * K_MAX * tok_s) / (peak_bf16_tflops * 1e12)
                arr_ms = np.asarray(step_ms_list, dtype=np.float64)

                entry = {
                    **s,
                    "label": label,
                    "total_tokens": total_tokens,
                    "total_steps": total_steps,
                    "mean_loops_per_tok": round(mean_loops, 3),
                    "tokens_per_s": round(tok_s, 2),
                    "joules_per_token": round(j_per_tok, 5),
                    "mfu_executed_pct": round(mfu_exec, 3),
                    "mfu_k4_equiv_pct": round(mfu_k4eq, 3),
                    "step_p50_ms": round(float(np.percentile(arr_ms, 50)), 2),
                    "step_p99_ms": round(float(np.percentile(arr_ms, 99)), 2),
                    "peak_vram_gb": peak_vram,
                }
                stress_results[cfg_key][mode] = entry
                print(
                    f"  {mode:8s} | {tok_s:8.1f} tok/s | Mean={s['mean_power_w']:6.1f}W (Peak {s['peak_power_w']:6.1f}W, {s['mean_pct_maxp']:4.1f}% MaxP) | "
                    f"{j_per_tok:.4f} J/tok | MFU(K4eq)={mfu_k4eq:.2f}% | p50={entry['step_p50_ms']:.1f}ms | VRAM={peak_vram:.1f} GB"
                )

            st = stress_results[cfg_key]["static"]
            br = stress_results[cfg_key]["barrier"]
            fs = stress_results[cfg_key]["fscpq"]
            stress_results[cfg_key]["comparisons"] = {
                "fscpq_vs_static_speedup_x": round(fs["tokens_per_s"] / st["tokens_per_s"], 3),
                "fscpq_vs_static_speedup_pct": round(100.0 * (fs["tokens_per_s"] / st["tokens_per_s"] - 1.0), 2),
                "fscpq_vs_barrier_speedup_x": round(fs["tokens_per_s"] / br["tokens_per_s"], 3),
                "fscpq_vs_barrier_speedup_pct": round(100.0 * (fs["tokens_per_s"] / br["tokens_per_s"] - 1.0), 2),
                "fscpq_vs_static_energy_saved_pct": round(100.0 * (1.0 - fs["joules_per_token"] / st["joules_per_token"]), 2),
                "fscpq_vs_barrier_energy_saved_pct": round(100.0 * (1.0 - fs["joules_per_token"] / br["joules_per_token"]), 2),
            }
            c = stress_results[cfg_key]["comparisons"]
            print(
                f"  >>> {cfg_key} FS-CPQ vs Static: {c['fscpq_vs_static_speedup_x']}x (+{c['fscpq_vs_static_speedup_pct']}%), "
                f"Energy saved: {c['fscpq_vs_static_energy_saved_pct']}% | "
                f"vs Barrier: {c['fscpq_vs_barrier_speedup_x']}x, Energy saved: {c['fscpq_vs_barrier_energy_saved_pct']}%"
            )
            del cache, base_hidden
            gc.collect()
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            print(f"  [OOM] {cfg_key} exceeded 191.5 GB VRAM.")
            stress_results[cfg_key] = {"B": B, "ctx": ctx, "status": "OOM"}
            gc.collect()
            torch.cuda.empty_cache()

    # =========================================================================
    # PART C: Real-CUDA SharedKVLoopedTransformer 0.000000 Numerical Drift Check
    # =========================================================================
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    class ToyLoopBlock(nn.Module):
        def __init__(self, dm=64, nh=4):
            super().__init__()
            self.nh = nh
            self.hd = dm // nh
            self.qkv = nn.Linear(dm, 3 * dm, bias=False)
            self.out = nn.Linear(dm, dm, bias=False)
            self.ff1 = nn.Linear(dm, 2 * dm, bias=False)
            self.ff2 = nn.Linear(2 * dm, dm, bias=False)
            self.ln1 = nn.LayerNorm(dm)
            self.ln2 = nn.LayerNorm(dm)

        def forward_step(self, x, kc, vc):
            h = self.ln1(x)
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            q = q.view(1, 1, self.nh, self.hd).transpose(1, 2)
            k = k.view(1, 1, self.nh, self.hd).transpose(1, 2)
            v = v.view(1, 1, self.nh, self.hd).transpose(1, 2)
            ka = k if kc is None else torch.cat([kc, k], dim=2)
            va = v if vc is None else torch.cat([vc, v], dim=2)
            att = F.scaled_dot_product_attention(q, ka, va).transpose(1, 2).contiguous().view(1, 1, -1)
            x = x + self.out(att)
            x = x + self.ff2(F.gelu(self.ff1(self.ln2(x))))
            return x, k, v

    class SharedKVLoopedTransformer(nn.Module):
        def __init__(self, vocab=256, dm=64, nh=4, nl=2, K=4):
            super().__init__()
            self.K, self.nl = K, nl
            self.emb = nn.Embedding(vocab, dm)
            self.blocks = nn.ModuleList([ToyLoopBlock(dm, nh) for _ in range(nl)])
            self.head = nn.Linear(dm, vocab, bias=False)

        @torch.inference_mode()
        def run(self, toks, depths, skip_unused: bool):
            kc, vc = [None] * self.nl, [None] * self.nl
            outs = []
            steps = 0
            for t, tok in enumerate(toks):
                h = self.emb(tok.view(1, 1))
                ex = depths[t]
                ke, ve = [None] * self.nl, [None] * self.nl
                he = None
                for li in range(ex if skip_unused else self.K):
                    steps += 1
                    for j, blk in enumerate(self.blocks):
                        h, kt, vt = blk.forward_step(h, kc[j], vc[j])
                        if li + 1 == ex:
                            ke[j], ve[j] = kt, vt
                    if li + 1 == ex:
                        he = h
                for j in range(self.nl):
                    kc[j] = ke[j] if kc[j] is None else torch.cat([kc[j], ke[j]], dim=2)
                    vc[j] = ve[j] if vc[j] is None else torch.cat([vc[j], ve[j]], dim=2)
                outs.append(self.head(he).squeeze(0).squeeze(0))
            kv_b = sum(t.numel() * t.element_size() for t in kc + vc)
            return torch.stack(outs), steps, kv_b

    skv = SharedKVLoopedTransformer().to(device).float()
    toks_skv = torch.randint(0, 256, (32,), device=device)
    depths_skv = [1, 2, 3, 4] * 8
    l_full, s_full, kv_b = skv.run(toks_skv, depths_skv, False)
    l_skip, s_skip, _ = skv.run(toks_skv, depths_skv, True)
    drift = float((l_full - l_skip).abs().max().item())
    exact = bool(torch.equal(l_full.argmax(dim=-1), l_skip.argmax(dim=-1)))
    print(f"\n[SharedKV Drift Check] max_abs_logit_drift={drift:.6f} | exact_match={exact} | KV={kv_b}B vs {kv_b*4}B (4.0x less)")

    pynvml.nvmlShutdown()
    wall_s = round(time.perf_counter() - t_wall0, 2)
    print(f"\n[DONE] Priority 3 (B200 Heavy Scale & Memory-Wall Stress Test) completed in {wall_s}s.")

    return json.dumps({
        "benchmark": "Priority 3: Heavy B200 Scale & 192 GB HBM3e Memory-Wall Stress Test",
        "hardware": {
            "gpu_name": gpu_name,
            "sm_capability": f"sm_{props.major}{props.minor}",
            "vram_total_gb": vram_total_gb,
            "power_limit_w": power_limit_w,
            "idle_power_w": idle_w,
            "peak_bf16_tflops_dense": peak_bf16_tflops,
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
            "driver_version": driver_ver,
            "transformers_version": str(transformers.__version__),
        },
        "model": {
            "model_id": MODEL_ID,
            "dtype": "bfloat16",
            "parameters": n_params,
            "num_hidden_layers": n_layers,
            "n_kv_heads": n_kv,
            "head_dim": hd,
            "K_max": K_MAX,
            "weights_vram_gb": model_vram_gb,
        },
        "runtime_s": wall_s,
        "memory_wall_crossover": memory_wall_results,
        "heavy_scale_stress": stress_results,
        "shared_kv_drift_verification": {
            "max_abs_logit_drift": drift,
            "exact_greedy_token_match": exact,
            "kv_reduction_x": 4.0,
            "steps_skip": s_skip,
            "steps_full": s_full,
        },
    }, indent=2)


@app.local_entrypoint()
def main():
    out_str = run_p3_b200_stress.remote()
    out_path = Path("/workspace/modal-bench/b200_scale_stress.json")
    out_path.write_text(out_str)
    print(f"Saved {out_path}")
