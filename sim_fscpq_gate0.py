#!/usr/bin/env python3
"""
Pre-Gate Discrete-Event Queue Simulator for Fixed-Slot Cyclic Pipeline Queue (FS-CPQ).

Evaluates Eqs. (9)-(10) and Algorithm 1 of:
  "From Fixed-Depth to Dynamic Looping at Trillion-Parameter MoE Scale:
   A Systems Architecture and Validation Plan" (Sabrina Hennessy-Utsch, Dec 2026).

Scope & Honesty Note:
  This is a deterministic discrete-event queue simulation in abstract pipeline ticks
  (NOT a physical GPU wall-clock benchmark). It tests slot utilization, Little's Law
  convergence, P_loop-stage causal recycling, correlated hard-token admission starvation,
  coda accumulator flush behavior, and admission-reservation mitigation.

Usage:
  python3 sim_fscpq_gate0.py
"""

import json
import os
import math
from collections import deque
from dataclasses import dataclass
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class SimConfig:
    B_slot: int = 4096
    K_max: int = 4
    P_loop: int = 2
    B_coda: int = 2048
    T_flush: int = 4
    reserve_new_frac: float = 0.0  # 0.0 = plain FS-CPQ; e.g. 0.10 = 10% new-token floor
    seed: int = 42


def draw_depths(rng: np.random.Generator, n: int, probs: np.ndarray) -> np.ndarray:
    """Draw n integer token depths in {1, ..., len(probs)}."""
    if n <= 0:
        return np.empty(0, dtype=np.int32)
    return rng.choice(len(probs), size=n, p=probs).astype(np.int32) + 1


def run_fscpq_trace(
    cfg: SimConfig,
    T_ticks: int,
    regime_schedule: list[np.ndarray],
) -> dict:
    """
    Strictly causal P_loop-stage FS-CPQ discrete-event simulation.

    Each token entering Stage 0 at tick t exits Stage (P_loop - 1) at end of tick
    t + P_loop - 1. Non-exiting tokens recycle into Stage 0 at tick t + P_loop.
    Wait-to-admit latency is measured for a steady arrival stream at rate
    lambda_arr = B_slot / k_bar_ref (or tracked directly as slot-residence ticks
    plus starvation-induced admission stall ticks).
    """
    rng = np.random.default_rng(cfg.seed)

    # Ring-indexed recycle buffers: ring m = t % P_loop holds arrays of
    # (remaining_loops, total_target_depth, admit_tick)
    # Using parallel numpy arrays for speed & exactness.
    ring_rem = [np.empty(0, dtype=np.int32) for _ in range(cfg.P_loop)]
    ring_admit = [np.empty(0, dtype=np.int32) for _ in range(cfg.P_loop)]

    # Optional hold buffer when reserve_new_frac > 0 preempts excess recycled tokens
    hold_rem = np.empty(0, dtype=np.int32)
    hold_admit = np.empty(0, dtype=np.int32)

    # Coda accumulator buffer state
    coda_count = 0
    coda_oldest_tick = None
    coda_full_flushes = 0
    coda_timeout_flushes = 0
    coda_flush_sizes = []

    B_rec_hist = np.zeros(T_ticks, dtype=np.int32)
    B_new_hist = np.zeros(T_ticks, dtype=np.int32)
    B_exit_hist = np.zeros(T_ticks, dtype=np.int32)
    hold_hist = np.zeros(T_ticks, dtype=np.int32)
    residence_ticks = []  # ticks from Stage-0 admission to Stage-(P_loop-1) exit

    min_new_floor = int(round(cfg.reserve_new_frac * cfg.B_slot))

    for t in range(T_ticks):
        m = t % cfg.P_loop
        arr_rem = ring_rem[m]
        arr_admit = ring_admit[m]

        # Merge any held recycled tokens (FIFO priority for oldest tokens)
        if len(hold_rem) > 0:
            comb_rem = np.concatenate([hold_rem, arr_rem])
            comb_admit = np.concatenate([hold_admit, arr_admit])
        else:
            comb_rem = arr_rem
            comb_admit = arr_admit

        max_rec_allowed = cfg.B_slot - min_new_floor
        if len(comb_rem) > max_rec_allowed:
            # Keep oldest tokens in active slots; defer newest recycled tokens to hold buffer
            order = np.argsort(comb_admit, kind="stable")
            keep_idx = order[:max_rec_allowed]
            defer_idx = order[max_rec_allowed:]
            act_rec_rem = comb_rem[keep_idx]
            act_rec_admit = comb_admit[keep_idx]
            hold_rem = comb_rem[defer_idx]
            hold_admit = comb_admit[defer_idx]
        else:
            act_rec_rem = comb_rem
            act_rec_admit = comb_admit
            hold_rem = np.empty(0, dtype=np.int32)
            hold_admit = np.empty(0, dtype=np.int32)

        n_rec = len(act_rec_rem)
        n_new = cfg.B_slot - n_rec
        assert n_rec + n_new == cfg.B_slot

        B_rec_hist[t] = n_rec
        B_new_hist[t] = n_new
        hold_hist[t] = len(hold_rem)

        # Draw depths for newly admitted tokens from current tick's regime distribution
        new_depths = draw_depths(rng, n_new, regime_schedule[t])
        new_admit = np.full(n_new, t, dtype=np.int32)

        # Pack fixed-shape slot [B_slot, d]
        slot_rem = np.concatenate([act_rec_rem, new_depths])
        slot_admit = np.concatenate([act_rec_admit, new_admit])

        # Execute Stages 0 -> P_loop - 1; decrement remaining loops at Stage (P_loop - 1) exit
        slot_rem = slot_rem - 1
        exit_mask = (slot_rem == 0)
        stay_mask = ~exit_mask

        n_exit = int(np.sum(exit_mask))
        B_exit_hist[t] = n_exit

        # Completion time is end of tick t + P_loop - 1 => residence = (t + P_loop) - admit_tick
        if n_exit > 0:
            res = (t + cfg.P_loop) - slot_admit[exit_mask]
            residence_ticks.append(res)

            # Enqueue exited tokens into coda accumulator buffer
            if coda_count == 0:
                coda_oldest_tick = t + cfg.P_loop - 1
            coda_count += n_exit
            while coda_count >= cfg.B_coda:
                coda_full_flushes += 1
                coda_flush_sizes.append(cfg.B_coda)
                coda_count -= cfg.B_coda
                coda_oldest_tick = (t + cfg.P_loop - 1) if coda_count > 0 else None

        # Check coda max-latency flush timeout at end of tick t + P_loop - 1
        if coda_count > 0 and coda_oldest_tick is not None:
            age = (t + cfg.P_loop - 1) - coda_oldest_tick
            if age >= cfg.T_flush:
                coda_timeout_flushes += 1
                coda_flush_sizes.append(coda_count)
                coda_count = 0
                coda_oldest_tick = None

        # Store non-exiting tokens in ring m so they re-enter Stage 0 at tick t + P_loop
        ring_rem[m] = slot_rem[stay_mask]
        ring_admit[m] = slot_admit[stay_mask]

    all_res = np.concatenate(residence_ticks) if residence_ticks else np.array([0])
    total_flushes = coda_full_flushes + coda_timeout_flushes

    # Compute naive barrier dynamic & static K_max baselines over same regime schedule
    # Under Naive Barrier Dynamic on batch B_slot, batch executes max(k_i) passes,
    # and strictly causal P_loop stages leave alternating bubbles unless P_loop batches overlap;
    # even with optimal P_loop-way pipelining of barrier batches, a batch of 4096 tokens
    # almost surely contains at least one k=K_max token: P(max=K_max) = 1 - (1 - p_Kmax)^4096.
    naive_barrier_steps = []
    for t in range(T_ticks):
        p_kmax = regime_schedule[t][-1]
        # Exact expected max of B_slot i.i.d. draws from regime_schedule[t]
        cdf = np.cumsum(regime_schedule[t])
        # E[max] = sum_{j=0}^{K-1} (1 - cdf[j]^B_slot)
        e_max = 1.0 + sum(1.0 - (cdf[j] ** cfg.B_slot) for j in range(len(cdf) - 1))
        naive_barrier_steps.append(e_max)
    naive_barrier_tput = float(np.mean([cfg.B_slot / m for m in naive_barrier_steps]))
    static_kmax_tput = cfg.B_slot / cfg.K_max

    return {
        "B_rec": B_rec_hist,
        "B_new": B_new_hist,
        "B_exit": B_exit_hist,
        "hold": hold_hist,
        "residence": all_res,
        "mean_tput": float(np.mean(B_exit_hist[cfg.P_loop * cfg.K_max :])),
        "steady_new": float(np.mean(B_new_hist[cfg.P_loop * cfg.K_max :])),
        "steady_rec": float(np.mean(B_rec_hist[cfg.P_loop * cfg.K_max :])),
        "starve_10pct_frac": float(np.mean(B_new_hist[cfg.P_loop :] < 0.10 * cfg.B_slot)),
        "starve_zero_frac": float(np.mean(B_new_hist[cfg.P_loop :] == 0)),
        "p50_res": float(np.percentile(all_res, 50)),
        "p95_res": float(np.percentile(all_res, 95)),
        "p99_res": float(np.percentile(all_res, 99)),
        "max_res": float(np.max(all_res)),
        "coda_full_flushes": coda_full_flushes,
        "coda_timeout_flushes": coda_timeout_flushes,
        "coda_timeout_rate": (coda_timeout_flushes / total_flushes) if total_flushes > 0 else 0.0,
        "naive_barrier_tput": naive_barrier_tput,
        "static_kmax_tput": static_kmax_tput,
    }


def make_markov_schedule(
    T_ticks: int,
    p_easy: np.ndarray,
    p_hard: np.ndarray,
    hard_frac: float,
    mean_burst_len: float,
    seed: int,
) -> list[np.ndarray]:
    """Two-state Markov chain with exact stationary hard fraction and mean burst length."""
    rng = np.random.default_rng(seed)
    p_h_to_e = min(1.0, 1.0 / mean_burst_len)
    # Detailed balance: hard_frac * p_h_to_e = (1 - hard_frac) * p_e_to_h
    p_e_to_h = min(1.0, (hard_frac / (1.0 - hard_frac)) * p_h_to_e)
    state = 0  # 0 = easy, 1 = hard
    sched = []
    for _ in range(T_ticks):
        sched.append(p_hard if state == 1 else p_easy)
        u = rng.random()
        if state == 0 and u < p_e_to_h:
            state = 1
        elif state == 1 and u < p_h_to_e:
            state = 0
    return sched


def main():
    results = {}

    # ------------------------------------------------------------------
    # Experiment 1: Steady i.i.d. workload (Little's Law verification)
    # ------------------------------------------------------------------
    p_iid = np.array([0.35, 0.25, 0.20, 0.20])  # exact k_bar = 2.25
    k_bar_iid = float(np.sum(np.arange(1, 5) * p_iid))
    cfg_iid = SimConfig(B_slot=4096, K_max=4, P_loop=2, B_coda=2048, T_flush=4, seed=42)
    res_iid = run_fscpq_trace(cfg_iid, T_ticks=400, regime_schedule=[p_iid] * 400)
    littles_pred = cfg_iid.B_slot / k_bar_iid
    results["exp1_iid"] = {
        "k_bar_exact": k_bar_iid,
        "littles_law_B_new": littles_pred,
        "sim_steady_B_new": res_iid["steady_new"],
        "rel_error_pct": abs(res_iid["steady_new"] - littles_pred) / littles_pred * 100.0,
        "sim_mean_tput": res_iid["mean_tput"],
        "static_kmax_tput": res_iid["static_kmax_tput"],
        "naive_barrier_tput": res_iid["naive_barrier_tput"],
        "speedup_vs_static": res_iid["mean_tput"] / res_iid["static_kmax_tput"],
        "p50_res": res_iid["p50_res"],
        "p99_res": res_iid["p99_res"],
        "coda_timeout_rate": res_iid["coda_timeout_rate"],
    }

    # ------------------------------------------------------------------
    # Experiment 2: Deterministic 25-tick Correlated Hard-Token Wave
    # ------------------------------------------------------------------
    p_base = np.array([0.60, 0.20, 0.10, 0.10])   # k_bar = 1.70 (easy/mixed baseline)
    p_burst = np.array([0.00, 0.00, 0.00, 1.00])  # k_bar = 4.00 (100% K_max reasoning burst)
    T_wave = 120
    wave_sched = [p_burst if 40 <= t < 65 else p_base for t in range(T_wave)]

    wave_plain = run_fscpq_trace(
        SimConfig(B_slot=4096, K_max=4, P_loop=2, B_coda=2048, T_flush=4, reserve_new_frac=0.0, seed=42),
        T_ticks=T_wave,
        regime_schedule=wave_sched,
    )
    wave_res10 = run_fscpq_trace(
        SimConfig(B_slot=4096, K_max=4, P_loop=2, B_coda=2048, T_flush=4, reserve_new_frac=0.10, seed=42),
        T_ticks=T_wave,
        regime_schedule=wave_sched,
    )
    # Recovery time: ticks after t=65 until B_new stays within 10% of baseline B_slot/2.0 = 2048
    base_target = 4096 / 1.70
    rec_ticks_p = {}
    for p_loop in [1, 2, 4]:
        r_p = run_fscpq_trace(
            SimConfig(B_slot=4096, K_max=4, P_loop=p_loop, B_coda=2048, T_flush=4, reserve_new_frac=0.0, seed=42),
            T_ticks=T_wave,
            regime_schedule=wave_sched,
        )
        # First tick >= 65 where rolling 4-tick mean of B_new >= 0.90 * base_target
        rec_t = None
        for tt in range(65, T_wave - 4):
            if np.mean(r_p["B_new"][tt : tt + 4]) >= 0.90 * base_target:
                rec_t = tt - 65
                break
        rec_ticks_p[f"P_loop={p_loop}"] = {
            "peak_rec_frac": float(np.max(r_p["B_rec"][40:75]) / 4096.0),
            "min_new_tokens": int(np.min(r_p["B_new"][40:75])),
            "recovery_ticks": rec_t,
            "p99_res": r_p["p99_res"],
        }

    results["exp2_wave"] = {
        "plain_peak_rec_frac": float(np.max(wave_plain["B_rec"][40:75]) / 4096.0),
        "plain_min_new": int(np.min(wave_plain["B_new"][40:75])),
        "plain_starve_10pct_ticks_in_burst": int(np.sum(wave_plain["B_new"][40:70] < 410)),
        "plain_p99_res": wave_plain["p99_res"],
        "plain_max_res": wave_plain["max_res"],
        "res10_min_new": int(np.min(wave_res10["B_new"][40:75])),
        "res10_p99_res": wave_res10["p99_res"],
        "res10_max_res": wave_res10["max_res"],
        "res10_peak_hold": int(np.max(wave_res10["hold"])),
        "by_P_loop": rec_ticks_p,
    }

    # ------------------------------------------------------------------
    # Experiment 3: Markov Regime-Switching Correlation Sweep (1000 ticks)
    # ------------------------------------------------------------------
    p_easy = np.array([0.50, 0.25, 0.20, 0.05])  # k_bar = 1.80
    p_hard = np.array([0.00, 0.00, 0.10, 0.90])  # k_bar = 3.90
    burst_lens = [1, 5, 10, 20, 40]
    sweep_plain = []
    sweep_res10 = []
    for bl in burst_lens:
        sched = make_markov_schedule(1000, p_easy, p_hard, hard_frac=0.25, mean_burst_len=bl, seed=100 + bl)
        rp = run_fscpq_trace(
            SimConfig(B_slot=4096, K_max=4, P_loop=2, B_coda=2048, T_flush=4, reserve_new_frac=0.0, seed=42),
            T_ticks=1000,
            regime_schedule=sched,
        )
        rr = run_fscpq_trace(
            SimConfig(B_slot=4096, K_max=4, P_loop=2, B_coda=2048, T_flush=4, reserve_new_frac=0.10, seed=42),
            T_ticks=1000,
            regime_schedule=sched,
        )
        sweep_plain.append({
            "burst_len": bl,
            "tput": rp["mean_tput"],
            "speedup_vs_static": rp["mean_tput"] / rp["static_kmax_tput"],
            "naive_tput": rp["naive_barrier_tput"],
            "starve_10pct_pct": rp["starve_10pct_frac"] * 100.0,
            "p99_res": rp["p99_res"],
            "coda_timeout_pct": rp["coda_timeout_rate"] * 100.0,
        })
        sweep_res10.append({
            "burst_len": bl,
            "tput": rr["mean_tput"],
            "speedup_vs_static": rr["mean_tput"] / rr["static_kmax_tput"],
            "starve_10pct_pct": rr["starve_10pct_frac"] * 100.0,
            "p99_res": rr["p99_res"],
            "max_res": rr["max_res"],
        })
    results["exp3_markov_sweep"] = {"plain": sweep_plain, "res10": sweep_res10}

    # ------------------------------------------------------------------
    # Experiment 4: Coda Flush Timeout Sensitivity (T_flush in {2, 4, 8})
    # ------------------------------------------------------------------
    sched_m20 = make_markov_schedule(1000, p_easy, p_hard, hard_frac=0.25, mean_burst_len=20, seed=120)
    coda_sens = {}
    for tf in [2, 4, 8]:
        rt = run_fscpq_trace(
            SimConfig(B_slot=4096, K_max=4, P_loop=2, B_coda=2048, T_flush=tf, reserve_new_frac=0.0, seed=42),
            T_ticks=1000,
            regime_schedule=sched_m20,
        )
        coda_sens[f"T_flush={tf}"] = {
            "full_flushes": rt["coda_full_flushes"],
            "timeout_flushes": rt["coda_timeout_flushes"],
            "timeout_rate_pct": rt["coda_timeout_rate"] * 100.0,
        }
    results["exp4_coda_flush"] = coda_sens

    # ------------------------------------------------------------------
    # Experiment 5: K_max=8 Sensitivity Check (i.i.d. k_bar=3.5)
    # ------------------------------------------------------------------
    p_k8 = np.array([0.20, 0.20, 0.15, 0.15, 0.10, 0.10, 0.05, 0.05])  # k_bar = 3.45
    k_bar_8 = float(np.sum(np.arange(1, 9) * p_k8))
    r_k8 = run_fscpq_trace(
        SimConfig(B_slot=4096, K_max=8, P_loop=2, B_coda=2048, T_flush=4, reserve_new_frac=0.0, seed=42),
        T_ticks=400,
        regime_schedule=[p_k8] * 400,
    )
    results["exp5_kmax8"] = {
        "k_bar_exact": k_bar_8,
        "littles_law_B_new": 4096 / k_bar_8,
        "sim_steady_B_new": r_k8["steady_new"],
        "speedup_vs_static": r_k8["mean_tput"] / r_k8["static_kmax_tput"],
        "p99_res": r_k8["p99_res"],
    }

    print(json.dumps(results, indent=2))

    # ------------------------------------------------------------------
    # Generate Publication-Grade Vector Figure 4 (fig4_gate0_sim.pdf)
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "font.size": 8.8,
        "axes.labelsize": 9.2,
        "axes.titlesize": 9.2,
        "legend.fontsize": 7.3,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.linewidth": 0.8,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.05), dpi=300)

    # Panel (a): Correlated 25-tick Hard-Token Wave (P_loop=2, B_slot=4096)
    ticks = np.arange(T_wave)
    rec_pct_plain = wave_plain["B_rec"] / 4096.0 * 100.0
    new_pct_plain = wave_plain["B_new"] / 4096.0 * 100.0
    new_pct_res10 = wave_res10["B_new"] / 4096.0 * 100.0

    ax1.axvspan(40, 65, color="#f8e6e6", alpha=0.80, zorder=0, label=r"Hard burst ($\bar{k}=4.0$)")
    ax1.plot(ticks, rec_pct_plain, color="#b2182b", linewidth=1.6, label=r"Plain FS-CPQ: $B_{\mathrm{rec}}$ (%)")
    ax1.plot(ticks, new_pct_plain, color="#1f77b4", linewidth=1.6, label=r"Plain FS-CPQ: $B_{\mathrm{new}}$ (%)")
    ax1.plot(ticks, new_pct_res10, color="#1b7837", linewidth=1.4, linestyle="--", label=r"10% Floor: $B_{\mathrm{new}}$ (%)")
    ax1.axhline(100.0 / 1.70, color="#666666", linestyle=":", linewidth=0.9)

    ax1.annotate(
        "Admission\nstarvation",
        xy=(46, new_pct_plain[46]),
        xytext=(10, 13),
        fontsize=7.2,
        color="#8b0000",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#8b0000", lw=0.8),
    )
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-3, 130)
    ax1.set_xlabel(r"Pipeline Tick $\tau$ ($P_{\mathrm{loop}}=2$, $B_{\mathrm{slot}}=4096$)")
    ax1.set_ylabel(r"Slot Occupancy (% of $B_{\mathrm{slot}}$)")
    ax1.set_title(r"(a) Hard-Token Burst Starvation & Recovery")
    ax1.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="#cccccc", handlelength=1.3, columnspacing=0.8, fontsize=6.8)

    # Panel (b): Markov Burst-Length Sweep — Throughput Speedup & Starvation Rate
    x_pos = np.arange(len(burst_lens))
    sp_plain = [d["speedup_vs_static"] for d in sweep_plain]
    sp_res10 = [d["speedup_vs_static"] for d in sweep_res10]
    sp_naive = [d["naive_tput"] / 1024.0 for d in sweep_plain]
    starve_plain = [d["starve_10pct_pct"] for d in sweep_plain]

    ax2.plot(x_pos, sp_plain, marker="o", markersize=4.5, color="#1f77b4", linewidth=1.7, label=r"Plain FS-CPQ")
    ax2.plot(x_pos, sp_res10, marker="s", markersize=4.2, color="#1b7837", linewidth=1.5, linestyle="--", label=r"10% Floor FS-CPQ")
    ax2.plot(x_pos, sp_naive, marker="^", markersize=4.5, color="#7f7f7f", linewidth=1.4, linestyle=":", label=r"Naive / Static $K_{\max}$")
    ax2.set_ylim(0.85, 2.38)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([str(b) for b in burst_lens])
    ax2.set_xlabel(r"Mean Hard-Burst Length $L_{\mathrm{burst}}$ (ticks)")
    ax2.set_ylabel(r"Throughput vs. Static $K_{\max}$ ($\times$)")
    ax2.set_title(r"(b) Markov Burst Sweep (25% Hard Fraction)")
    ax2.grid(True, linestyle=":", linewidth=0.5, alpha=0.6)

    ax2_r = ax2.twinx()
    ax2_r.bar(x_pos, starve_plain, width=0.38, color="#d95f02", alpha=0.30, label=r"Starvation ($B_{\mathrm{new}}<10$%)")
    ax2_r.set_ylim(0, 14)
    ax2_r.set_ylabel(r"Starvation Ticks (%)", color="#b34700")
    ax2_r.tick_params(axis="y", labelcolor="#b34700")

    # Combined legend for ax2
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, frameon=True, framealpha=0.95, edgecolor="#cccccc", handlelength=1.3, columnspacing=0.6, fontsize=6.3)

    fig.suptitle("Pre-Gate Discrete-Event Queue Simulation of FS-CPQ (Abstract Pipeline Ticks; No Physical GPU Benchmarks)", fontsize=8.4, style="italic", y=0.99, color="#333333")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig4_gate0_sim.pdf")
    plt.savefig(out_path, format="pdf", bbox_inches="tight")
    print("Saved", out_path)


if __name__ == "__main__":
    main()
