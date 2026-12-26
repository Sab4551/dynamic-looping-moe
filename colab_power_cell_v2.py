# --- Gate 2B: Live Tesla T4 GPU Power & Energy Benchmark (B=64 Batched + Single-Request) ---
import subprocess, threading, time, json
import numpy as np
import torch
import matplotlib.pyplot as plt

def query_gpu_power():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=power.draw,power.limit,utilization.gpu,utilization.memory",
         "--format=csv,noheader,nounits"],
        text=True
    ).strip().splitlines()[0]
    pw, plim, ugpu, umem = [float(x.strip()) for x in out.split(",")]
    return pw, plim, ugpu, umem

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
                pw, plim, ugpu, umem = query_gpu_power()
                self.samples.append((t, pw, plim, ugpu, umem))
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
        plim = self.samples[0][2] if self.samples else 70.0
        ugpus = [s[3] for s in self.samples] or [0.0]
        umems = [s[4] for s in self.samples] or [0.0]
        mean_w = float(np.mean(pws))
        peak_w = float(np.max(pws))
        energy_j = mean_w * dur
        return {
            "duration_s": round(dur, 3),
            "n_samples": len(pws),
            "power_limit_w": round(plim, 2),
            "mean_power_w": round(mean_w, 2),
            "peak_power_w": round(peak_w, 2),
            "mean_pct_tdp": round(100.0 * mean_w / plim, 1),
            "peak_pct_tdp": round(100.0 * peak_w / plim, 1),
            "energy_joules": round(energy_j, 2),
            "mean_gpu_util_pct": round(float(np.mean(ugpus)), 1),
            "mean_mem_util_pct": round(float(np.mean(umems)), 1),
        }

pw0, plim0, u0, m0 = query_gpu_power()
print(f"Idle baseline: {pw0:.1f} W / {plim0:.1f} W TDP ({100*pw0/plim0:.1f}%), GPU util {u0:.0f}%")

# Resolve engine and jobs from live Colab notebook globals
_eng = globals().get("eng") or globals().get("engine")
if _eng is None:
    for _k, _v in list(globals().items()):
        if hasattr(_v, "kv_bank") or hasattr(_v, "step") or _v.__class__.__name__.lower().endswith("engine"):
            _eng = _v
            print(f"Found engine global: {_k} ({_v.__class__.__name__})")
            break

_jobs = globals().get("JOBS")
_methods = globals().get("METHODS")
if _eng is None or _jobs is None or _methods is None:
    raise RuntimeError(f"Missing live globals: eng={_eng is not None}, JOBS={_jobs is not None}, METHODS={_methods is not None}")

# Part A: Batched serving power & energy at B=64 (5 trials each)
batched_power = {}
B_TEST = 64
N_PWR_TRIALS = 5
for m_key, m_label, m_fn in _methods:
    _ = m_fn(_eng, _jobs, B_TEST)
    torch.cuda.synchronize()
    time.sleep(0.5)
    total_tokens = 0
    step_p99s = []
    with PowerSampler(0.05) as ps:
        for _ in range(N_PWR_TRIALS):
            res = m_fn(_eng, _jobs, B_TEST)
            total_tokens += int(res["tokens"])
            sd = step_durations(res["t_steps"])
            if sd:
                step_p99s.append(float(np.percentile(sd, 99)))
    s = ps.summary()
    s["label"] = m_label
    s["total_tokens"] = total_tokens
    s["tokens_per_s"] = round(total_tokens / s["duration_s"], 2)
    s["joules_per_token"] = round(s["energy_joules"] / max(total_tokens, 1), 4)
    s["tokens_per_watt_s"] = round(total_tokens / max(s["energy_joules"], 1e-6), 3)
    s["step_p99_ms_mean"] = round(float(np.mean(step_p99s)), 2) if step_p99s else None
    batched_power[m_key] = s
    print(f"[B=64 {m_key:10s}] {s['mean_power_w']:5.1f} W avg ({s['mean_pct_tdp']:4.1f}% TDP) | peak {s['peak_power_w']:5.1f} W | {s['tokens_per_s']:6.1f} tok/s | {s['joules_per_token']:.4f} J/tok")

# Part B: Single-request GSM8K decode power (first 3 questions across 4 modes for exact J/question)
single_power = {}
_prompts = globals().get("PROMPTS_GSM8K") or []
if _prompts and "answer_one" in globals() and "set_mode" in globals():
    sub_prompts = _prompts[:3]
    for m_key, m_steps, m_tau in [("fixed1", 1, None), ("fixed2", 2, None), ("fixed4", 4, None), ("adaptive", 4, 0.7)]:
        set_mode(m_steps, m_tau)
        torch.cuda.synchronize()
        time.sleep(0.5)
        n_tok = 0
        with PowerSampler(0.05) as ps:
            for pr in sub_prompts:
                out = answer_one(pr)
                n_tok += (len(out[1]) if isinstance(out[1], (list, tuple)) else int(out[1])) if isinstance(out, tuple) else int(out.get("generated_tokens", 0))
        s = ps.summary()
        s["n_questions"] = len(sub_prompts)
        s["total_tokens"] = n_tok
        s["joules_per_question"] = round(s["energy_joules"] / max(len(sub_prompts), 1), 2)
        s["joules_per_token"] = round(s["energy_joules"] / max(n_tok, 1), 4)
        single_power[m_key] = s
        print(f"[Single {m_key:9s}] {s['mean_power_w']:5.1f} W avg ({s['mean_pct_tdp']:4.1f}% TDP) | peak {s['peak_power_w']:5.1f} W | {s['joules_per_question']:6.1f} J/q | {s['joules_per_token']:.4f} J/tok")
    set_mode(4, None)

power_out = {
    "gpu": torch.cuda.get_device_name(0),
    "idle_power_w": round(pw0, 2),
    "power_limit_w": round(plim0, 2),
    "batched_b64": batched_power,
    "single_3q": single_power,
}
with open("/content/gate2_power_results.json", "w") as f:
    json.dump(power_out, f, indent=2)

# Clean 2-panel chart
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=220)
m_order = ["static", "barrier", "fscpq", "fscpq_res"]
m_lbls = ["Static\n(K=4)", "Naive\nBarrier", "FS-CPQ", "FS-CPQ\n+10% res"]
cols = ["#6baed6", "#9ecae1", "#31a354", "#e6550d"]

ax = axes[0]
avgs = [batched_power[k]["mean_power_w"] for k in m_order]
pks = [batched_power[k]["peak_power_w"] for k in m_order]
x = np.arange(len(m_order))
ax.bar(x - 0.18, avgs, width=0.35, color="#3182bd", label="Mean Power (W)")
ax.bar(x + 0.18, pks, width=0.35, color="#fd8d3c", label="Peak Power (W)")
ax.axhline(plim0, color="#b30000", linestyle="--", linewidth=1.2, label=f"T4 TDP Limit ({plim0:.0f} W)")
ax.set_xticks(x); ax.set_xticklabels(m_lbls)
ax.set_ylim(0, plim0 * 1.18)
ax.set_ylabel("GPU Power Draw (Watts)")
ax.set_title("Live T4 Power Draw at B=64\n(Avg & Peak vs Max Sustained Power)", fontweight="bold")
ax.legend(fontsize=8.5, loc="lower right")
ax.grid(axis="y", alpha=0.25)

ax = axes[1]
jpt = [batched_power[k]["joules_per_token"] for k in m_order]
bars = ax.bar(m_lbls, jpt, color=cols, width=0.58, edgecolor="#222222", linewidth=0.6)
for b, val in zip(bars, jpt):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + max(jpt)*0.02, f"{val:.3f} J", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_ylim(0, max(jpt) * 1.22)
ax.set_ylabel("Energy per Decoded Token (Joules)")
ax.set_title("Energy Cost per Token at B=64\n(Lower = More Energy-Efficient)", fontweight="bold")
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig("/content/gate2_power_chart.png", dpi=220, bbox_inches="tight", facecolor="white")
print("DONE: saved /content/gate2_power_results.json and /content/gate2_power_chart.png")
