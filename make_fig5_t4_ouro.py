#!/usr/bin/env python3
"""Publication-grade vector Figure 5 from gate1_t4_results.json (every number read from the JSON)."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description="Regenerate Figure 5 on CPU from gate1_t4_results.json.")
parser.add_argument("--output-dir", type=Path, default=R, help="Directory for fig5_t4_ouro.pdf (default: repository root)")
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
SRC = R / "gate1_t4_results.json"
OUT = args.output_dir / "fig5_t4_ouro.pdf"
d = json.load(open(SRC))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "font.size": 9.0,
    "axes.labelsize": 9.6,
    "axes.titlesize": 9.6,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "axes.linewidth": 0.8,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.25), dpi=300)

# ---------------- Panel (a): throughput ----------------
Bs = ["16", "32", "64"]
methods = [
    ("static", r"Static $K_{\max}=4$", "#7f7f7f"),
    ("barrier", "Naive Barrier", "#d95f02"),
    ("fscpq", "FS-CPQ", "#1f77b4"),
    ("fscpq_res", "FS-CPQ + 10% reservation", "#1b7837"),
]
x = np.arange(len(Bs))
w = 0.2
for i, (key, label, col) in enumerate(methods):
    means = [d["results"][B][key]["tokens_per_s_mean"] for B in Bs]
    stds = [d["results"][B][key]["tokens_per_s_std"] for B in Bs]
    ax1.bar(x + (i - 1.5) * w, means, w, yerr=stds, color=col, edgecolor="black",
            linewidth=0.4, capsize=2.2, error_kw=dict(elinewidth=0.8, capthick=0.8),
            label=label, zorder=3)
ax1.set_xticks(x)
ax1.set_xticklabels([f"$B={B}$" for B in Bs])
ax1.set_xlabel(r"Batch / slot size $B$")
ax1.set_ylabel("Decode throughput (tok/s)")
ax1.set_ylim(0, 345)
ax1.set_yticks([0, 50, 100, 150, 200, 250, 300])
ax1.set_title(r"(a) Measured Decode Throughput ($\tau=0.7$)")
ax1.grid(True, axis="y", linestyle=":", linewidth=0.5, alpha=0.6, zorder=0)
ax1.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95, edgecolor="#cccccc",
           handlelength=1.2, columnspacing=0.8, fontsize=7.2)
ek = d["exit_profile"]["0.7"]["mean_k"]
ax1.text(0.985, 0.75, f"Error bars: $\\pm 1$ std ({d['n_trials']} trials)\n"
         f"$\\mathbb{{E}}[k]={ek:.2f}/4$; ceiling $4/\\mathbb{{E}}[k]={4/ek:.2f}\\times$",
         transform=ax1.transAxes, ha="right", va="top", fontsize=7.4, color="#333333",
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", lw=0.6))

# ---------------- Panel (b): hard-token wave ----------------
bf = d["burst"]["fscpq"]
br = d["burst"]["fscpq_res"]
sf = np.arange(bf["steps"])
sr = np.arange(br["steps"])
nf = np.array(bf["new_frac_hist"]) * 100.0
nr = np.array(br["new_frac_hist"]) * 100.0
ax2.plot(sf, nf, color="#1f77b4", linewidth=1.6, marker="o", markersize=3.2,
         label=f"FS-CPQ ({bf['starvation_steps']}/{bf['steps']} starvation steps)")
ax2.plot(sr, nr, color="#1b7837", linewidth=1.5, linestyle="--", marker="s", markersize=3.0,
         label=f"FS-CPQ + 10% reservation ({br['starvation_steps']}/{br['steps']})")
ax2.axhline(10.0, color="#b2182b", linestyle="--", linewidth=1.0, label="10% new-token floor")
# Mark plain FS-CPQ starvation steps: zero new-token share while slots are full (early/mid run, not the drain tail)
starve_idx = [i for i in range(len(nf)) if nf[i] < 10.0 and bf["occ_hist"][i] >= 0.999 and i < len(nf) - 4]
for j, i in enumerate(starve_idx):
    ax2.plot([i], [nf[i]], marker="v", color="#b2182b", markersize=6.5, zorder=5,
             label="FS-CPQ starvation step" if j == 0 else None)
ax2.axvspan(len(nf) - 3.5, len(nf) - 0.5, color="#eeeeee", zorder=0)
ax2.text(len(nf) - 2.8, 62, "drain\n(queue\nempty)", ha="center", va="center", fontsize=7.0, color="#555555")
ax2.set_xlim(-0.6, len(nf) - 0.4)
ax2.set_ylim(-5, 118)
ax2.set_xticks(range(0, len(nf), 4))
ax2.set_xlabel(f"GPU step ($B={bf['B']}$, {d['n_jobs']} decode tokens)")
ax2.set_ylabel("Slots running new tokens (%)")
ax2.set_title(f"(b) Hard-Token Wave ($B={bf['B']}$): Admission Share")
ax2.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#cccccc",
           handlelength=1.6, fontsize=7.0)

fig.suptitle(f"Single-GPU Decode Microbenchmark: {d['model_id']} on {d['gpu']} (FP16; $P_{{\\mathrm{{loop}}}}=1$; not multi-node Gate 1)",
             fontsize=8.6, style="italic", y=0.995, color="#333333")
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(OUT, format="pdf", bbox_inches="tight")
print("Saved", OUT, "starvation idx", starve_idx)
