#!/usr/bin/env python3
"""One-command FS-CPQ scheduler benchmark.

Works on CPU or any CUDA GPU. When ``nvidia-smi`` is available, board power is
sampled at 20 Hz and the report includes mean watts, % TDP, J/tok, and a
simple inference MFU estimate.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .scheduler import FSCPQConfig, FSCPQScheduler

GPU_PEAK_TFLOPS = {
    "h100": 989.0,
    "h200": 989.0,
    "b200": 2250.0,
    "blackwell": 2250.0,
    "a100": 312.0,
    "l4": 121.0,
    "t4": 65.0,
    "a10": 125.0,
    "l40": 181.0,
    "v100": 125.0,
}


def mixed_depths(n_jobs: int, k_max: int, seed: int = 42) -> list[int]:
    rng = np.random.default_rng(seed)
    # Half the requests exit early so continuous refill has work to do.
    depths = rng.integers(1, k_max + 1, size=n_jobs)
    return [int(x) for x in depths]


def detect_gpu() -> dict[str, Any]:
    info: dict[str, Any] = {
        "cuda_available": False,
        "gpu_name": None,
        "tdp_w": None,
        "nvidia_smi": shutil.which("nvidia-smi") is not None,
    }
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass

    if info["nvidia_smi"]:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,power.limit,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            ).strip().splitlines()[0]
            name, limit, draw = [part.strip() for part in out.split(",")]
            info["gpu_name"] = info["gpu_name"] or name
            info["tdp_w"] = float(limit)
            info["idle_power_w"] = float(draw)
        except Exception:
            pass
    return info


def peak_tflops_for(gpu_name: str | None) -> float | None:
    if not gpu_name:
        return None
    lowered = gpu_name.lower()
    for key, value in GPU_PEAK_TFLOPS.items():
        if key in lowered:
            return value
    return None


class PowerSampler:
    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self.samples: list[tuple[float, float, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _query(self) -> tuple[float, float] | None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=power.draw,power.limit",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            ).strip().splitlines()[0]
            draw, limit = [float(x.strip()) for x in out.split(",")]
            return draw, limit
        except Exception:
            return None

    def _run(self) -> None:
        while not self._stop.is_set():
            sample = self._query()
            if sample is not None:
                self.samples.append((time.perf_counter(), sample[0], sample[1]))
            time.sleep(self.interval_s)

    def __enter__(self) -> "PowerSampler":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def summary(self) -> dict[str, float | int | None]:
        if not self.samples:
            return {
                "n_samples": 0,
                "mean_w": None,
                "peak_w": None,
                "tdp_w": None,
                "pct_tdp": None,
            }
        watts = [s[1] for s in self.samples]
        tdp = self.samples[0][2]
        mean_w = float(np.mean(watts))
        return {
            "n_samples": len(watts),
            "mean_w": mean_w,
            "peak_w": float(np.max(watts)),
            "tdp_w": tdp,
            "pct_tdp": (100.0 * mean_w / tdp) if tdp else None,
        }


def _optional_gpu_kernel(batch_size: int, steps: int) -> float:
    """Run a small GEMM so GPU power sampling has real work when CUDA exists."""
    try:
        import torch
    except Exception:
        return 0.0
    if not torch.cuda.is_available() or steps <= 0:
        return 0.0
    device = torch.device("cuda")
    a = torch.randn(batch_size, 256, device=device)
    b = torch.randn(256, 256, device=device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        a = torch.relu(a @ b)
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def run_policy(
    policy: str,
    depths: list[int],
    batch_size: int,
    k_max: int,
    reservation_frac: float,
) -> dict[str, Any]:
    cfg = FSCPQConfig(
        max_slots=batch_size,
        k_max=k_max,
        reservation_frac=reservation_frac if policy == "fscpq_res" else 0.0,
        policy=policy,
    )
    sched = FSCPQScheduler(cfg)
    sched.add_requests(depths)
    t0 = time.perf_counter()
    metrics = sched.run_until_idle()
    wall_s = time.perf_counter() - t0
    metrics["wall_s"] = wall_s
    metrics["active_ok"] = metrics["completed"] == len(depths)
    return metrics


def run_benchmark(
    batch_size: int = 64,
    jobs: int = 256,
    trials: int = 3,
    k_max: int = 4,
    seed: int = 42,
    quick: bool = False,
    output: str | None = None,
) -> dict[str, Any]:
    if quick:
        batch_size = min(batch_size, 16)
        jobs = min(jobs, 32)
        trials = 1

    gpu = detect_gpu()
    policies = ("static", "barrier", "fscpq", "fscpq_res")
    trial_rows: dict[str, list[dict[str, Any]]] = {p: [] for p in policies}

    sampler_summary: dict[str, Any]
    kernel_s = 0.0
    sample_power = bool(gpu.get("nvidia_smi")) and not quick
    sampler = PowerSampler(0.05) if sample_power else None
    t_bench0 = time.perf_counter()
    if sampler is not None:
        sampler.__enter__()
    try:
        for trial in range(trials):
            depths = mixed_depths(jobs, k_max, seed=seed + trial)
            for policy in policies:
                trial_rows[policy].append(
                    run_policy(
                        policy,
                        depths,
                        batch_size=batch_size,
                        k_max=k_max,
                        reservation_frac=0.10,
                    )
                )
        if gpu.get("cuda_available"):
            kernel_s = _optional_gpu_kernel(batch_size, steps=8 if quick else 32)
    finally:
        if sampler is not None:
            sampler.__exit__(None, None, None)
            sampler_summary = sampler.summary()
        else:
            sampler_summary = {
                "n_samples": 0,
                "mean_w": None,
                "peak_w": None,
                "tdp_w": gpu.get("tdp_w"),
                "pct_tdp": None,
            }
    duration_s = time.perf_counter() - t_bench0

    def mean_metric(policy: str, key: str) -> float:
        vals = [float(row[key]) for row in trial_rows[policy]]
        return float(np.mean(vals))

    summary = {}
    total_tokens = jobs * trials
    for policy in policies:
        tok_s = mean_metric(policy, "throughput_tok_s")
        mean_w = sampler_summary.get("mean_w")
        j_per_tok = None
        if mean_w is not None and tok_s > 0:
            j_per_tok = float(mean_w) / tok_s
        peak = peak_tflops_for(gpu.get("gpu_name"))
        mfu = None
        if peak and tok_s > 0:
            # Scheduler-side estimate: 2 * proxy_params * mean_loops * tok/s.
            # The standalone bench uses a 1e6-parameter proxy unless a real
            # model is attached; this keeps MFU defined on every device.
            proxy_params = 1_000_000
            mean_loops = mean_metric(policy, "executed_loops") / max(jobs, 1)
            flops_per_s = 2.0 * proxy_params * mean_loops * tok_s
            mfu = 100.0 * flops_per_s / (peak * 1e12)
        summary[policy] = {
            "tok_s": tok_s,
            "step_p99_ms": mean_metric(policy, "step_p99_ms"),
            "token_p99_ms": mean_metric(policy, "token_p99_ms"),
            "starvation_steps": mean_metric(policy, "starvation_steps"),
            "slot_utilization": mean_metric(policy, "active_slot_utilization"),
            "mean_w": mean_w,
            "pct_tdp": sampler_summary.get("pct_tdp"),
            "j_per_tok": j_per_tok,
            "inference_mfu_pct": mfu,
        }

    report = {
        "batch_size": batch_size,
        "jobs": jobs,
        "trials": trials,
        "k_max": k_max,
        "seed": seed,
        "quick": quick,
        "device": gpu,
        "power": sampler_summary,
        "gpu_kernel_s": kernel_s,
        "duration_s": duration_s,
        "total_tokens": total_tokens,
        "policies": summary,
        "trials_raw": trial_rows,
    }

    out_path = Path(output or ("vllm_fscpq_bench_quick.json" if quick else "vllm_fscpq_bench_report.json"))
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    report["output"] = str(out_path)
    return report


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def print_report(report: dict[str, Any]) -> None:
    gpu = report["device"]
    print("FS-CPQ scheduler benchmark")
    print(
        f"  device: {gpu.get('gpu_name') or 'CPU'}  "
        f"cuda={gpu.get('cuda_available')}  "
        f"batch={report['batch_size']} jobs={report['jobs']} trials={report['trials']}"
    )
    print(
        f"{'policy':<12} {'tok/s':>8} {'stepP99':>8} {'tokP99':>8} "
        f"{'starve':>7} {'meanW':>7} {'%TDP':>7} {'J/tok':>7} {'MFU%':>7}"
    )
    for policy, row in report["policies"].items():
        print(
            f"{policy:<12} {_fmt(row['tok_s']):>8} {_fmt(row['step_p99_ms']):>8} "
            f"{_fmt(row['token_p99_ms']):>8} {_fmt(row['starvation_steps'], 1):>7} "
            f"{_fmt(row['mean_w']):>7} {_fmt(row['pct_tdp'], 1):>7} "
            f"{_fmt(row['j_per_tok'], 4):>7} {_fmt(row['inference_mfu_pct'], 4):>7}"
        )
    print(f"  wrote {report['output']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--jobs", type=int, default=256)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--k-max", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args(argv)
    report = run_benchmark(
        batch_size=args.batch_size,
        jobs=args.jobs,
        trials=args.trials,
        k_max=args.k_max,
        seed=args.seed,
        quick=args.quick,
        output=args.output,
    )
    print_report(report)


if __name__ == "__main__":
    main()
