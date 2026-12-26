"""Tests for the installable FS-CPQ scheduler plugin."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
from pathlib import Path

import numpy as np

from vllm_fscpq.plugin import VLLMFSCPQSchedulerAdapter, register
from vllm_fscpq.scheduler import FSCPQConfig, FSCPQScheduler


def _mixed_depths(n: int = 128, k_max: int = 4, seed: int = 0) -> list[int]:
    rng = np.random.default_rng(seed)
    return [int(x) for x in rng.integers(1, k_max + 1, size=n)]


def _hard_wave_depths(n: int = 96) -> list[int]:
    # Easy prefix, then a wave of max-depth requests, then easy again.
    depths = [1] * (n // 3) + [4] * (n // 3) + [1] * (n - 2 * (n // 3))
    return depths


def _run(policy: str, depths: list[int], max_slots: int = 16, reservation_frac: float = 0.0):
    cfg = FSCPQConfig(
        max_slots=max_slots,
        k_max=4,
        reservation_frac=reservation_frac,
        policy=policy,
    )
    sched = FSCPQScheduler(cfg)
    sched.add_requests(depths)
    max_active = 0
    while sched.has_work():
        plan = sched.schedule_step()
        max_active = max(max_active, plan.active_slots)
        assert plan.active_slots <= cfg.max_slots
        sched.complete_step()
    metrics = sched.metrics()
    metrics["max_active"] = max_active
    return metrics


def test_editable_install_and_entry_point_discovery():
    repo = Path(__file__).resolve().parents[1]
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-e", str(repo), "--no-build-isolation"],
        stdout=subprocess.DEVNULL,
    )
    eps = importlib.metadata.entry_points()
    selected = eps.select(group="vllm.general_plugins")
    matches = [ep for ep in selected if ep.name == "fscpq"]
    assert matches, "vllm.general_plugins entry point fscpq was not discovered"
    loaded = matches[0].load()
    result = loaded()
    assert result["adapter"] == "vllm_fscpq.plugin:VLLMFSCPQSchedulerAdapter"

    scripts = eps.select(group="console_scripts")
    script_names = {ep.name for ep in scripts}
    assert "vllm-fscpq-bench" in script_names


def test_register_is_safe_without_vllm():
    result = register()
    assert "registered" in result
    adapter = VLLMFSCPQSchedulerAdapter(max_slots=8, policy="fscpq")
    adapter.add_request(1, 2)
    plan = adapter.schedule_step()
    assert plan.active_slots <= 8
    adapter.complete_step()


def test_slot_conservation_all_policies():
    depths = _mixed_depths()
    for policy in ("static", "barrier", "fscpq", "fscpq_res"):
        metrics = _run(policy, depths, max_slots=16, reservation_frac=0.10 if policy == "fscpq_res" else 0.0)
        assert metrics["max_active"] <= 16
        assert metrics["completed"] == len(depths)


def test_reservation_eliminates_starvation():
    depths = _hard_wave_depths()
    plain = _run("fscpq", depths, max_slots=16, reservation_frac=0.0)
    reserved = _run("fscpq_res", depths, max_slots=16, reservation_frac=0.10)
    assert reserved["starvation_steps"] == 0
    assert reserved["completed"] == len(depths)
    # Plain FS-CPQ is allowed to starve; the reserved policy must not.
    assert reserved["starvation_steps"] <= plain["starvation_steps"]


def test_fscpq_beats_static_and_barrier_on_mixed_depths():
    depths = _mixed_depths(n=128, seed=1)
    static = _run("static", depths, max_slots=16)
    barrier = _run("barrier", depths, max_slots=16)
    fscpq = _run("fscpq", depths, max_slots=16)
    assert fscpq["throughput_tok_s"] > static["throughput_tok_s"]
    assert fscpq["throughput_tok_s"] > barrier["throughput_tok_s"]
    assert fscpq["token_p99_ms"] <= static["token_p99_ms"]
    assert fscpq["token_p99_ms"] <= barrier["token_p99_ms"]


def test_cli_quick_benchmark(tmp_path: Path):
    out = tmp_path / "quick.json"
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "vllm_fscpq.bench",
            "--quick",
            "--output",
            str(out),
        ]
    )
    assert out.exists()
    text = out.read_text()
    assert "fscpq" in text
    assert "tok_s" in text
