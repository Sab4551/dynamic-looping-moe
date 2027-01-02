#!/usr/bin/env python3
"""Regenerate the GSM8K accuracy/speed charts used as Figures 8 and 10.

Uses the same notebook plotting layout and the same raw JSON values.
Only label placement and axis padding change, so plotted points stay identical.

Usage:
  python3 plot_gsm8k_label_fix.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
KEYS = ["fixed1", "fixed2", "fixed4", "adaptive"]
COLORS = ["#9ecae1", "#6baed6", "#3182bd", "#e6550d"]


def load_acc(path: Path) -> dict:
    data = json.loads(path.read_text())
    return data["accuracy_vs_loop_depth"]


def plot_chart(acc: dict, out_path: Path, dpi: int) -> None:
    labels = [acc[k]["label"].replace("tau=", "τ=") for k in KEYS]
    n_questions = acc[KEYS[0]]["n_questions"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

    accs = [acc[k]["accuracy_pct"] for k in KEYS]
    bars = axes[0].bar(labels, accs, color=COLORS)
    for bar, key in zip(bars, KEYS):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{acc[key]['correct']}/{acc[key]['n_questions']}",
            ha="center",
            fontsize=9,
        )
    axes[0].set_ylim(0, max(100, max(accs) + 10))
    axes[0].set_ylabel("GSM8K exact-match accuracy (%)")
    axes[0].set_title(f"Accuracy vs mode ({n_questions} GSM8K questions)")
    axes[0].tick_params(axis="x", labelrotation=15)

    x = np.arange(len(KEYS))
    width = 0.38
    ax2 = axes[1]
    ax2.bar(
        x - width / 2,
        [acc[k]["tokens_per_s"] for k in KEYS],
        width,
        color="#3182bd",
        label="throughput (tok/s)",
    )
    ax2.set_ylabel("generated tokens / s", color="#3182bd")
    ax2b = ax2.twinx()
    ax2b.bar(
        x + width / 2,
        [acc[k]["latency_ms"]["p99"] / 1000.0 for k in KEYS],
        width,
        color="#fdae6b",
        label="P99 latency (s)",
    )
    ax2b.set_ylabel("P99 per-question latency (s)", color="#d94801")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15)
    ax2.set_title("Throughput and P99 latency")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")

    xs = [acc[k]["tokens_per_s"] for k in KEYS]
    ys = [acc[k]["accuracy_pct"] for k in KEYS]
    for key, color in zip(KEYS, COLORS):
        axes[2].scatter(
            acc[key]["tokens_per_s"],
            acc[key]["accuracy_pct"],
            s=90,
            color=color,
            zorder=3,
        )

    # Keep every plotted value unchanged. Move labels so they stay inside the
    # axes and do not float away from their points.
    xmin, xmax = min(xs), max(xs)
    pad = max(1.6, 0.18 * (xmax - xmin))
    axes[2].set_xlim(xmin - pad, xmax + pad)
    axes[2].set_ylim(min(ys) - 8, max(ys) + 8)

    offsets = {
        "fixed1": (-10, 12),
        "fixed2": (8, 8),
        "fixed4": (10, -18),
        "adaptive": (8, 12),
    }
    aligns = {
        "fixed1": "right",
        "fixed2": "left",
        "fixed4": "left",
        "adaptive": "left",
    }
    for key in KEYS:
        axes[2].annotate(
            acc[key]["label"],
            (acc[key]["tokens_per_s"], acc[key]["accuracy_pct"]),
            textcoords="offset points",
            xytext=offsets[key],
            ha=aligns[key],
            va="top" if key == "fixed4" else "bottom",
            fontsize=8,
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6),
        )

    axes[2].set_xlabel("generated tokens / s")
    axes[2].set_ylabel("GSM8K exact-match accuracy (%)")
    axes[2].set_title("Accuracy vs speed (Pareto view)")
    axes[2].grid(alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main() -> None:
    fig8 = load_acc(ROOT / "gate2_gsm8k_results_NEW_1jan2027.json")
    fig10 = load_acc(ROOT / "gate2_gsm8k_results_from_notebook_output_NEW_1jan2027.json")

    # Figure 8 copies share the same bytes in the current repository.
    for rel, dpi in [
        ("figures/new-1jan/gate2_gsm8k_chart_NEW.png", 300),
        ("figures/gate2_gsm8k_chart_NEW_1jan2027.png", 300),
        ("gate2_gsm8k_chart_NEW_1jan2027.png", 300),
    ]:
        plot_chart(fig8, ROOT / rel, dpi=dpi)

    # Keep one Colab chart. The labels-separated file is left in place unused.
    for rel, dpi in [
        ("figures/new-1jan/colab_gsm8k_chart_from_notebook_NEW.png", 100),
        ("figures/colab_gsm8k_chart_from_notebook_NEW_1jan2027.png", 100),
    ]:
        plot_chart(fig10, ROOT / rel, dpi=dpi)


if __name__ == "__main__":
    main()
