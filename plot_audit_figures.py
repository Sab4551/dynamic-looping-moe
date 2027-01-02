#!/usr/bin/env python3
"""Regenerate Figures 7, 11, 17, 20, and 25 on CPU from the repository's raw JSON data.

Requires NumPy and Matplotlib.
Usage:
  python3 plot_audit_figures.py                 # write to the repository's figure paths
  python3 plot_audit_figures.py --output-dir X  # write under X, preserving relative paths
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent


def _output(o, relative):
    path = o / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    return path



def plot_figures_7_and_11(O):
    plt.rcdefaults()
    N = chr(10)
    WARN = "#8B1E1E"

    g = json.loads((R / "gate2_gsm8k_results.json").read_text())
    p = json.loads((R / "gate2_power_results.json").read_text())
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 11.5})

    def clean(ax):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    # Figure 7
    acc = g["accuracy_vs_loop_depth"]
    ks = ["fixed1", "fixed2", "fixed4", "adaptive"]
    labels = ["Fixed 1" + N + "loop", "Fixed 2" + N + "loops", "Fixed 4" + N + "loops", "Adaptive" + N + "(τ=0.7)"]
    sv = g["serving"]["results"]["64"]
    modes = ["static", "barrier", "fscpq", "fscpq_res"]

    fig, axes = plt.subplots(1, 3, figsize=(3387/220, 1012/220), dpi=220)
    x = np.arange(4)

    ax = axes[0]
    vals = [acc[k]["accuracy_pct"] for k in ks]
    ax.bar(x, vals, width=0.62, color=["#a6cee3", "#6baed6", "#2171b5", "#e6550d"], edgecolor="#333333", lw=0.7)
    for i, k in enumerate(ks):
        a = acc[k]
        ax.text(i, vals[i] + 1.2, f"{a['correct']}/{a['n_questions']}" + N + f"({a['avg_chosen_loop_depth_per_token']:.2f} loops)",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 102)
    ax.set_ylabel("GSM8K exact-match accuracy (%)")
    ax.set_title("Real Math Accuracy vs Loop Depth" + N + "(50 GSM8K test questions)")
    clean(ax)

    ax = axes[1]
    w = 0.36
    ax2 = ax.twinx()
    toks = [acc[k]["tokens_per_s"] for k in ks]
    lat = [acc[k]["latency_ms"]["p99"] / 1000 for k in ks]
    b1 = ax.bar(x-w/2, toks, w, color="#3182bd", label="Throughput (tok/s)", zorder=3)
    b2 = ax2.bar(x+w/2, lat, w, color="#fd8d3c", label="P99 latency (s)", zorder=3)
    ax.set_ylim(0, 18)
    ax2.set_ylim(0, 80)
    ax.set_xlim(-0.5, 3.5)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Generated tokens / s", color="#3182bd")
    ax2.set_ylabel("P99 per-question latency (s)", color="#d95f02")
    ax.tick_params(axis="y", colors="#3182bd")
    ax2.tick_params(axis="y", colors="#d95f02")
    ax.set_title("Single-Request Speed & P99 Latency" + N + "(Default Ouro code computes all 4 loops)")
    clean(ax)
    ax.legend(handles=[b1, b2], loc="upper center", fontsize=8.5)

    ax = axes[2]
    ax2 = ax.twinx()
    toks = [sv[k]["tokens_per_s_mean"] for k in modes]
    steps = [sv[k]["step_latency_ms"]["p99"] for k in modes]
    b1 = ax.bar(x-w/2, toks, w, color="#31a354", label="Throughput (tok/s)", zorder=3)
    b2 = ax2.bar(x+w/2, steps, w, color="#756bb1", label="Step P99 (ms)", zorder=3)
    ax.set_ylim(0, 250)
    ax2.set_ylim(0, 250*300/225)
    ax2.set_yticks([0, 50, 100, 150, 200, 250, 300])
    ax.set_xlim(-0.5, 3.5)
    ax.set_xticks(x, ["Static" + N + "(K=4)", "Naive" + N + "Barrier", "FS-CPQ", "FS-CPQ" + N + "+10% res"])
    ax.set_ylabel("Batched throughput (tok/s)", color="#218c45")
    ax2.set_ylabel("Decode-step P99 latency (ms)", color="#756bb1")
    ax.tick_params(axis="y", colors="#218c45")
    ax2.tick_params(axis="y", colors="#756bb1")
    ax.set_title("Batched Serving on GSM8K Prompts (B=64)" + N + "Superseded (SlotCache bug)")
    ax.legend(handles=[b1, b2], loc="upper right", fontsize=8.5)
    clean(ax)
    # Keep the same relative scaling as the original: throughput 0-225 matched latency 0-300.
    ax2.set_ylim(0, 250 * 300 / 225)

    fig.tight_layout()
    fig.savefig(_output(O, "gate2_gsm8k_chart_clean.png"), dpi=220, facecolor="white")
    plt.close(fig)

    # Figure 11
    d = p["batched_b64"]
    plt.rcParams.update({"axes.labelsize": 11, "axes.labelweight": "bold", "axes.titlesize": 12.5})
    fig, axes = plt.subplots(1, 2, figsize=(2705/220, 1143/220), dpi=220)
    x = np.arange(4)
    plabels = ["Static" + N + "(K=4)", "Naive" + N + "Barrier", "FS-CPQ", "FS-CPQ" + N + "+10% res"]

    ax = axes[0]
    mean = [d[k]["mean_power_w"] for k in modes]
    peak = [d[k]["peak_power_w"] for k in modes]
    w = 0.36
    b1 = ax.bar(x-w/2, mean, w, color="#2563eb", edgecolor="#1e40af", lw=0.7, label="Mean Power (W)")
    b2 = ax.bar(x+w/2, peak, w, color="#f97316", edgecolor="#c2410c", lw=0.7, label="Peak Power (W)")
    for i in range(4):
        # Keep the mean-power labels inside the bars so the 70 W reference line does not cross them.
        ax.text(i-w/2, mean[i]-2.4, f"{mean[i]:.1f}W", ha="center", va="top", fontsize=9, fontweight="bold", color="white", zorder=5)
        ax.text(i+w/2, peak[i]+1.5, f"{peak[i]:.1f}W", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#9a3412", zorder=5)
    l1 = ax.axhline(p["power_limit_w"], color="#ef4444", ls="--", lw=1.3, label=f"T4 Sustained Limit ({p['power_limit_w']:.1f} W)")
    l2 = ax.axhline(p["idle_power_w"], color="#9ca3af", ls=":", lw=1.5, label=f"Idle Baseline ({p['idle_power_w']:.1f} W)")
    ax.set_ylim(0, 115)
    ax.set_xticks(x, plabels)
    ax.set_ylabel("GPU Power Draw (Watts)")
    ax.set_title("Live Tesla T4 Power Draw (B=64)" + N + "Superseded (SlotCache bug)", fontsize=12.5)
    ax.legend(handles=[l1, l2, b1, b2], ncol=2, loc="lower center", frameon=False, fontsize=8.8,
              bbox_to_anchor=(0.5, -0.32))
    # place legend above the plotting area instead
    ax.get_legend().remove()
    ax.set_title("")
    ax.legend(handles=[l1, l2, b1, b2], ncol=2, loc="lower center", frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 1.0))
    clean(ax)

    ax = axes[1]
    js = [d[k]["joules_per_token"] for k in modes]
    colors = ["#60a5fa", "#93c5fd", "#9ca3af", "#ea580c"]
    edges = ["#2563eb", "#3b82f6", "#4b5563", "#c2410c"]
    ax.bar(x, js, width=0.62, color=colors, edgecolor=edges, lw=0.9)
    for i, v in enumerate(js):
        if i == 0:
            note = "(baseline)"
        elif i == 2:
            note = "Superseded" + N + "(SlotCache bug)"
        else:
            note = f"({100*(v/js[0]-1):+.1f}%)"
        ax.text(i, v + 0.014, f"{v:.3f} J" + N + note, ha="center", va="bottom",
                fontsize=9.5 if i != 2 else 8.8, fontweight="bold", color="#111827" if i != 2 else WARN)
    ax.set_ylim(0, 0.84)
    ax.set_xticks(x, plabels)
    ax.set_ylabel("Energy per Decoded Token (Joules)")
    clean(ax)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.canvas.draw()
    for i, ax in enumerate(axes):
        pos = ax.get_position()
        title = ("Live Tesla T4 Power Draw (B=64)" if i == 0 else "Energy per Token at B=64 (Lower = Better)")
        fig.text((pos.x0+pos.x1)/2, 0.985, title, ha="center", va="top", fontsize=12.5, fontweight="bold")

    fig.savefig(_output(O, "gate2_power_chart_clean.png"), dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    plt.close('all')


def plot_figure_17(O):
    plt.rcdefaults()
    with open(R / "benchmarks/modal_h100_b200/h100_b200_combined_results.json") as f:
        data = json.load(f)

    t4 = data["t4_gate2b_b64"]
    h100 = data["h100"]["results_by_batch"]
    b200 = data["b200"]["results_by_batch"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # Color palette (clean publication colors)
    C_H100_ST = "#6B8EAD"
    C_H100_FS = "#1B5E9A"
    C_B200_ST = "#7FB685"
    C_B200_FS = "#1B7A43"
    C_STATIC  = "#8C9AA8"
    C_FSCPQ   = "#1B5E9A"
    C_TDP     = "#D95F02"
    C_MFU     = "#1B7A43"

    # =====================================================================
    # Panel A: Throughput Scaling (tok/s) — Static vs FS-CPQ (H100 & B200)
    # =====================================================================
    ax = axes[0]
    batches = ["64", "128", "256", "512"]
    x = np.arange(len(batches))

    h_st = [h100[b]["static"]["tokens_per_s"] for b in batches]
    h_fs = [h100[b]["fscpq"]["tokens_per_s"] for b in batches]
    b_st = [b200[b]["static"]["tokens_per_s"] for b in batches]
    b_fs = [b200[b]["fscpq"]["tokens_per_s"] for b in batches]

    ax.plot(x, b_fs, marker="o", lw=2.4, ms=6.5, color=C_B200_FS, label="B200 FS-CPQ")
    ax.plot(x, b_st, marker="s", lw=1.8, ms=5.5, ls="--", color=C_B200_ST, label="B200 Static K=4")
    ax.plot(x, h_fs, marker="o", lw=2.4, ms=6.5, color=C_H100_FS, label="H100 FS-CPQ")
    ax.plot(x, h_st, marker="s", lw=1.8, ms=5.5, ls="--", color=C_H100_ST, label="H100 Static K=4")

    # Clean right-side endpoint labels at B=512 (zero overlap with any line)
    ax.text(3.08, b_fs[-1] + 60, f"{b_fs[-1]:,.1f}\n(+10.2%)", va="center", ha="left",
            fontsize=8.3, fontweight="bold", color=C_B200_FS)
    ax.text(3.08, b_st[-1] - 90, f"{b_st[-1]:,.1f}", va="center", ha="left",
            fontsize=8.0, color="#4B7A51")
    ax.text(3.08, h_fs[-1] + 110, f"{h_fs[-1]:,.1f}\n(+6.1%)", va="center", ha="left",
            fontsize=8.3, fontweight="bold", color=C_H100_FS)
    ax.text(3.08, h_st[-1] - 180, f"{h_st[-1]:,.1f}", va="center", ha="left",
            fontsize=8.0, color="#4A6B8A")

    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}" for b in batches])
    ax.set_xlim(-0.15, 3.85)
    ax.set_ylabel("Sustained Decode Throughput (tok/s)")
    ax.set_xlabel("Batch Size (Slots)")
    ax.set_title("A. Throughput Scaling: H100 vs. B200")
    ax.set_ylim(0, 4800)
    ax.grid(axis="y", ls=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.3, framealpha=0.95)

    # =====================================================================
    # Panel B: Energy per Token (J/tok) & % Saved (T4 vs H100 vs B200)
    # =====================================================================
    ax = axes[1]
    cats = ["T4\n(B=64)", "H100\n(B=64)", "B200\n(B=64)", "H100\n(B=512)", "B200\n(B=512)"]
    st_j = [
        t4["static"]["joules_per_token"],
        h100["64"]["static"]["joules_per_token"],
        b200["64"]["static"]["joules_per_token"],
        h100["512"]["static"]["joules_per_token"],
        b200["512"]["static"]["joules_per_token"],
    ]
    fs_j = [
        t4["fscpq"]["joules_per_token"],
        h100["64"]["fscpq"]["joules_per_token"],
        b200["64"]["fscpq"]["joules_per_token"],
        h100["512"]["fscpq"]["joules_per_token"],
        b200["512"]["fscpq"]["joules_per_token"],
    ]
    saved_pct = [100.0 * (1.0 - f / s) for s, f in zip(st_j, fs_j)]

    xb = np.arange(len(cats))
    w = 0.36
    bars_st = ax.bar(xb - w/2, st_j, width=w, color=C_STATIC, edgecolor="#444444", lw=0.6, label="Static K=4")
    bars_fs = ax.bar(xb + w/2, fs_j, width=w, color=C_FSCPQ, edgecolor="#103A60", lw=0.6, label="FS-CPQ")

    for i, (s, f, pct) in enumerate(zip(st_j, fs_j, saved_pct)):
        ax.text(xb[i] - w/2, s + 0.012, f"{s:.3f}", ha="center", va="bottom", fontsize=7.5, color="#444444")
        ax.text(xb[i] + w/2, f + 0.012, f"{f:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_FSCPQ)
        top_y = max(s, f) + 0.052
        if i == 0:
            ax.text(xb[i], top_y + 0.005, "Superseded" + chr(10) + "(SlotCache bug)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#8B1E1E",
                    bbox=dict(boxstyle="round,pad=0.20", fc="#FDF2F2", ec="#8B1E1E", lw=0.7))
        else:
            ax.text(xb[i], top_y, f"-{pct:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1B7A43",
                bbox=dict(boxstyle="round,pad=0.18", fc="#EAF6EE", ec="#1B7A43", lw=0.6))

    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylabel("Measured Energy per Token (J/tok)")
    ax.set_xlabel("GPU & Batch Size (Lower is Better)")
    ax.set_title("B. Energy per Token & FS-CPQ Savings")
    ax.set_ylim(0, 0.65)
    ax.grid(axis="y", ls=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.95)

    # =====================================================================
    # Panel C: Exact Inference MFU (%) vs Live Power (% TDP)
    # =====================================================================
    ax = axes[2]
    cats_c = ["T4\n(B=64)", "H100\n(B=64)", "H100\n(B=512)", "B200\n(B=64)", "B200\n(B=512)"]
    mfu_k4 = [
        t4["fscpq"]["mfu_k4_equiv_pct"],
        h100["64"]["fscpq"]["mfu_k4_equiv_pct"],
        h100["512"]["fscpq"]["mfu_k4_equiv_pct"],
        b200["64"]["fscpq"]["mfu_k4_equiv_pct"],
        b200["512"]["fscpq"]["mfu_k4_equiv_pct"],
    ]
    tdp_pct = [
        t4["fscpq"]["mean_pct_tdp"],
        h100["64"]["fscpq"]["mean_pct_tdp"],
        h100["512"]["fscpq"]["mean_pct_tdp"],
        b200["64"]["fscpq"]["mean_pct_tdp"],
        b200["512"]["fscpq"]["mean_pct_tdp"],
    ]
    watts = [
        t4["fscpq"]["mean_power_w"],
        h100["64"]["fscpq"]["mean_power_w"],
        h100["512"]["fscpq"]["mean_power_w"],
        b200["64"]["fscpq"]["mean_power_w"],
        b200["512"]["fscpq"]["mean_power_w"],
    ]

    xc = np.arange(len(cats_c))
    w2 = 0.36
    ax.bar(xc - w2/2, tdp_pct, width=w2, color="#F2A65A", edgecolor="#A85500", lw=0.6, label="Live Power (% of TDP)")
    ax.bar(xc + w2/2, mfu_k4, width=w2, color=C_MFU, edgecolor="#0E4A26", lw=0.6, label="Inference MFU (%, K=4 eq.)")

    for i in range(len(cats_c)):
        ax.text(xc[i] - w2/2, tdp_pct[i] + 1.8, f"{tdp_pct[i]:.1f}%\n({watts[i]:.0f}W)", ha="center", va="bottom",
                fontsize=7.3, color="#8A4300", fontweight="bold")
        ax.text(xc[i] + w2/2, mfu_k4[i] + 1.8, (f"{mfu_k4[i]:.3f}%" if mfu_k4[i] < 1.0 else f"{mfu_k4[i]:.2f}%"), ha="center", va="bottom",
                fontsize=7.6, color="#0E4A26", fontweight="bold")

    ax.set_xticks(xc)
    ax.set_xticklabels(cats_c, fontsize=8.8)
    ax.set_ylabel("Utilization (% of Peak Spec)")
    ax.set_xlabel("FS-CPQ Hardware Profile")
    ax.set_title("C. Power Floor (% TDP) vs. Inference MFU (%)")
    ax.set_ylim(0, 114)
    ax.grid(axis="y", ls=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.2, framealpha=0.95)

    fig.suptitle(
        "Live Hardware Benchmark: ByteDance/Ouro-2.6B (K_max=4) on Tesla T4, NVIDIA H100 80GB HBM3, and NVIDIA B200 192GB",
        fontsize=12.5, fontweight="bold", y=0.99
    )
    fig.text(0.5, 0.925, "H100 and B200: Synthetic E[k]=2.40 (not Ouro's learned gate)    |    T4 (B=64): Superseded (SlotCache bug)", ha="center", va="center", fontsize=10.5, color="#333333")
    plt.tight_layout(rect=[0, 0.01, 1, 0.90])
    out_path = _output(O, "figures/h100_b200_power_mfu_chart.png")
    plt.savefig(out_path, dpi=300, facecolor="white")
    print("Saved chart to", out_path)
    plt.close('all')


def plot_figure_20(O):
    plt.rcdefaults()
    with open(R / "benchmarks/modal_p2_b200_gsm8k/b200_live_gsm8k_adaptive.json") as f:
        data = json.load(f)

    runs = data["runs"]
    st = runs["static_k4"]
    br05 = runs["barrier_tau05"]
    fs05 = runs["fscpq_tau05"]
    br07 = runs["barrier_tau07"]
    fs07 = runs["fscpq_tau07"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
    })

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    C_ST = "#6B7C93"
    C_BR = "#D95F02"
    C_FS = "#1B7A43"

    # =====================================================================
    # Panel A: Real GSM8K Accuracy (%) vs Empirical Mean Exit Depth
    # =====================================================================
    ax = axes[0]
    labels_a = ["Static K=4\n(depth 4.00)", "Adaptive τ=0.7\n(depth 3.48)", "Adaptive τ=0.5\n(depth 3.11)"]
    x = np.arange(len(labels_a))
    accs = [st["accuracy_pct"], fs07["accuracy_pct"], fs05["accuracy_pct"]]
    depths = [st["mean_exit_depth"], fs07["mean_exit_depth"], fs05["mean_exit_depth"]]
    colors_a = [C_ST, "#2B6CB0", C_FS]

    bars = ax.bar(x, accs, width=0.52, color=colors_a, edgecolor="#222222", lw=0.7)
    for i, (acc, dep) in enumerate(zip(accs, depths)):
        ax.text(x[i], acc + 1.4, f"{acc:.1f}% ({int(round(acc))}/100)", ha="center", va="bottom",
                fontsize=9.5, fontweight="bold", color="#1A1A1A")
        ax.text(x[i], acc / 2.0, f"Mean Depth\n{dep:.2f} loops", ha="center", va="center",
                fontsize=9.0, fontweight="bold", color="white")

    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=9.2)
    ax.set_ylabel("Raw GSM8K Exact-Match Accuracy (%, N=100)")
    ax.set_title("A. Raw accuracy, no stop string, unreliable (see Table 31)")
    ax.set_ylim(0, 88)
    ax.grid(axis="y", ls=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # =====================================================================
    # Panel B: Live B200 Throughput (tok/s) & Energy (J/tok)
    # =====================================================================
    ax = axes[1]
    modes_b = ["Static\nK=4", "Barrier\nτ=0.7", "FS-CPQ\nτ=0.7", "Barrier\nτ=0.5", "FS-CPQ\nτ=0.5"]
    toks_b = [st["tokens_per_s"], br07["tokens_per_s"], fs07["tokens_per_s"], br05["tokens_per_s"], fs05["tokens_per_s"]]
    j_b = [st["joules_per_token"], br07["joules_per_token"], fs07["joules_per_token"], br05["joules_per_token"], fs05["joules_per_token"]]
    cols_b = [C_ST, C_BR, C_FS, C_BR, C_FS]

    xb = np.arange(len(modes_b))
    ax.bar(xb, toks_b, width=0.56, color=cols_b, edgecolor="#222222", lw=0.7, alpha=0.92)
    for i, (tk, jv) in enumerate(zip(toks_b, j_b)):
        ax.text(xb[i], tk + 5, f"{tk:.1f} tok/s", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#1A1A1A")
        ax.text(xb[i], tk * 0.48, f"{jv:.2f}\nJ/tok", ha="center", va="center", fontsize=8.4, fontweight="bold", color="white")

    d07 = 100.0 * (fs07["tokens_per_s"] / br07["tokens_per_s"] - 1.0)
    d05 = 100.0 * (fs05["tokens_per_s"] / br05["tokens_per_s"] - 1.0)
    j07 = 100.0 * (fs07["joules_per_token"] / br07["joules_per_token"] - 1.0)
    j05 = 100.0 * (fs05["joules_per_token"] / br05["joules_per_token"] - 1.0)
    ax.text(0.5, 0.97,
            f"Same-τ comparison, FS-CPQ vs. Barrier (throughput, energy/token):\n"
            f"τ=0.7: {d07:+.2f}% tok/s, {j07:.2f}% J/tok    |    τ=0.5: {d05:+.2f}% tok/s, {j05:.2f}% J/tok\n"
            "Static K=4 ran cold (no warmup)",
            transform=ax.transAxes, ha="center", va="top", fontsize=9.0, linespacing=1.5,
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.4", fc="#F5F5F5", ec="#777777", lw=0.7))

    ax.set_xticks(xb)
    ax.set_xticklabels(modes_b, fontsize=8.8)
    ax.set_ylabel("Live B200 Sustained Decode Throughput (tok/s)")
    ax.set_title("B. Live B200 Throughput & Energy (25,600 Tokens/Run)")
    ax.set_ylim(0, 465)
    ax.grid(axis="y", ls=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Live Ouro-2.6B Adaptive Exit Gate on 100 Real GSM8K Problems (NVIDIA B200 192 GB, BF16, 20 Hz NVML)",
        fontsize=12.0, fontweight="bold", y=0.99
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    out_path = _output(O, "figures/b200_live_gsm8k_adaptive_chart.png")
    plt.savefig(out_path, dpi=300, facecolor="white")
    print("Saved", out_path)
    plt.close('all')


def plot_figure_25(O):
    plt.rcdefaults()
    with open(R / "benchmarks/modal_p1_h200/multi_h100_power_stability.json") as f:
        data = json.load(f)

    hw = data["hardware"]
    maxp = hw["combined_maxp_w"]
    gpu_name = hw["gpu_name"]
    b2048 = data["results_by_total_batch"]["2048"]
    b1024 = data["results_by_total_batch"]["1024"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#CCCCCC",
    })

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0, 1.0]})
    fig.patch.set_facecolor("white")

    C_ST = "#6B7C93"
    C_BR = "#D95F02"
    C_FS = "#1B7A43"

    # =====================================================================
    # Panel A: Live 20 Hz 4-GPU Node Power Trace (% of 2,800 W MaxP) at B_total=2048
    # =====================================================================
    ax = axes[0]
    for key, label, col, lw, ls in [
        ("static",  f"Static K=4 (mean {b2048['static']['mean_pct_maxp']:.1f}%, |dP/dt| {b2048['static']['mean_abs_dpdt_w_per_s']:.0f} W/s)",  C_ST, 1.7, "--"),
        ("barrier", f"Naive Barrier (mean {b2048['barrier']['mean_pct_maxp']:.1f}%, |dP/dt| {b2048['barrier']['mean_abs_dpdt_w_per_s']:.0f} W/s)", C_BR, 1.9, "-"),
        ("fscpq", 'No-barrier ("FS-CPQ", shared microbatch depth, E[k]=2.40)\n(mean %.1f%%, |dP/dt| %.0f W/s)' % (b2048['fscpq']['mean_pct_maxp'], b2048['fscpq']['mean_abs_dpdt_w_per_s']), C_FS, 2.2, "-"),
    ]:
        ts = np.array(b2048[key]["timeseries"]["t_s"])
        pw = np.array(b2048[key]["timeseries"]["total_w"])
        pct = 100.0 * pw / maxp
        # Show steady-state window 0.5s to 8.8s cleanly
        m = (ts >= 0.5) & (ts <= 8.8)
        ax.plot(ts[m], pct[m], color=col, lw=lw, ls=ls, label=label, alpha=0.92)

    ax.axhline(100.0, color="#B22222", ls=":", lw=1.0, alpha=0.7)
    ax.text(8.75, 98.5, "2,800 W MaxP (100%)", ha="right", va="top", fontsize=8.0, color="#B22222")
    ax.set_xlabel("Elapsed Time (s) — Live 20 Hz NVML Sampling")
    ax.set_ylabel("4-GPU Node Power (% of 2,800 W MaxP)")
    ax.set_title("A. Live 4-GPU Node Power Trace (B_total = 2,048)")
    ax.set_xlim(0.5, 8.85)
    ax.set_ylim(25, 104)
    ax.grid(axis="y", ls=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", fontsize=7.9, framealpha=0.95)

    # =====================================================================
    # Panel B: Power Slew Rate |dP/dt| (W/s) — Rack Stability
    # =====================================================================
    ax = axes[1]
    groups = ["B_total = 1,024\n(256 / GPU)", "B_total = 2,048\n(512 / GPU)"]
    x = np.arange(len(groups))
    w = 0.25

    st_dp = [b1024["static"]["mean_abs_dpdt_w_per_s"], b2048["static"]["mean_abs_dpdt_w_per_s"]]
    br_dp = [b1024["barrier"]["mean_abs_dpdt_w_per_s"], b2048["barrier"]["mean_abs_dpdt_w_per_s"]]
    fs_dp = [b1024["fscpq"]["mean_abs_dpdt_w_per_s"], b2048["fscpq"]["mean_abs_dpdt_w_per_s"]]

    ax.bar(x - w, st_dp, width=w, color=C_ST, edgecolor="#333333", lw=0.6, label="Static K=4")
    ax.bar(x,     br_dp, width=w, color=C_BR, edgecolor="#7A3200", lw=0.6, label="Naive Barrier")
    ax.bar(x + w, fs_dp, width=w, color=C_FS, edgecolor="#0E4A26", lw=0.6, label='No-barrier ("FS-CPQ")')

    for i in range(2):
        ax.text(x[i] - w, st_dp[i] + 7, f"{st_dp[i]:.0f}", ha="center", va="bottom", fontsize=8.0, color="#444444")
        ax.text(x[i],     br_dp[i] + 7, f"{br_dp[i]:.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#A84300")
        ax.text(x[i] + w, fs_dp[i] + 7, f"{fs_dp[i]:.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_FS)
        red = 100.0 * (1.0 - fs_dp[i] / br_dp[i])
        ax.text(x[i] + 0.12, max(br_dp[i], fs_dp[i]) + 34, f"-{red:.1f}% vs Barrier", ha="center", va="bottom",
                fontsize=8.0, fontweight="bold", color=C_FS,
                bbox=dict(boxstyle="round,pad=0.18", fc="#EAF6EE", ec=C_FS, lw=0.6))

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9.0)
    ax.set_ylabel("Mean Power Slew Rate |dP/dt| (W/s)")
    ax.set_title("B. 4-GPU Node Power Slew Rate (Lower = Smoother)")
    ax.set_ylim(0, 415)
    ax.grid(axis="y", ls=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.2, framealpha=0.95)

    # =====================================================================
    # Panel C: Combined Throughput (tok/s) & Energy (J/tok)
    # =====================================================================
    ax = axes[2]
    st_j = [b1024["static"]["joules_per_token"], b2048["static"]["joules_per_token"]]
    br_j = [b1024["barrier"]["joules_per_token"], b2048["barrier"]["joules_per_token"]]
    fs_j = [b1024["fscpq"]["joules_per_token"], b2048["fscpq"]["joules_per_token"]]

    ax.bar(x - w, st_j, width=w, color=C_ST, edgecolor="#333333", lw=0.6, label="Static K=4")
    ax.bar(x,     br_j, width=w, color=C_BR, edgecolor="#7A3200", lw=0.6, label="Naive Barrier")
    ax.bar(x + w, fs_j, width=w, color=C_FS, edgecolor="#0E4A26", lw=0.6, label='No-barrier ("FS-CPQ")')

    for i, bobj in enumerate([b1024, b2048]):
        ax.text(x[i] - w, st_j[i] + 0.004, f"{st_j[i]:.3f}", ha="center", va="bottom", fontsize=7.8, color="#444444")
        ax.text(x[i],     br_j[i] + 0.004, f"{br_j[i]:.3f}", ha="center", va="bottom", fontsize=7.8, color="#A84300")
        ax.text(x[i] + w, fs_j[i] + 0.004, f"{fs_j[i]:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_FS)
        save_st = bobj["comparisons"]["fscpq_vs_static_energy_saved_pct"]
        sp_br = bobj["comparisons"]["fscpq_vs_barrier_speedup_x"]
        ax.text(x[i], max(st_j[i], br_j[i]) + 0.022, f"-{save_st:.1f}% J/tok vs Static\n{sp_br + 1e-9:.2f}x tok/s vs Barrier",
                ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=C_FS,
                bbox=dict(boxstyle="round,pad=0.20", fc="#EAF6EE", ec=C_FS, lw=0.6))

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9.0)
    ax.set_ylabel("Combined 4-GPU Energy per Token (J/tok)")
    ax.set_title("C. Node Energy Efficiency & Speedup")
    ax.set_ylim(0, 0.275)
    ax.grid(axis="y", ls=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.95)

    fig.suptitle(
        f"Live Multi-GPU Benchmark: 4x {gpu_name} (2,800 W MaxP) — ByteDance/Ouro-2.6B (BF16, K_max=4)",
        fontsize=12.5, fontweight="bold", y=0.99
    )
    fig.text(0.5, 0.012, 'Each microbatch uses one synthetic random shared depth (E[k]=2.40); No-barrier ("FS-CPQ") removes barrier.wait() without per-token refill.', ha="center", va="bottom", fontsize=10, color="#333333")
    plt.tight_layout(rect=[0, 0.055, 1, 0.94])
    out_path = _output(O, "figures/multi_h100_power_fluctuation_chart.png")
    plt.savefig(out_path, dpi=300, facecolor="white")
    print("Saved chart to", out_path)
    plt.close('all')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=R, help="root directory for generated images (default: repository root)")
    args = parser.parse_args()
    for plot in (plot_figures_7_and_11, plot_figure_17, plot_figure_20, plot_figure_25):
        matplotlib.rcParams.update(matplotlib.rcParamsDefault)
        matplotlib.use("Agg")
        plot(args.output_dir)


if __name__ == "__main__":
    main()
