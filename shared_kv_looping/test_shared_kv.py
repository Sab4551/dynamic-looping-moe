"""Tests for Ouro-style per-loop KV and Loop-Shared KV early exit."""

from __future__ import annotations

import torch

from shared_kv_looping.shared_kv_demo import (
    TinyLoopConfig,
    build_models,
    decode_sequence_per_loop,
    decode_sequence_shared,
    default_exit_depths,
    max_abs_diff,
    run_demo,
)


def _fixture(seq_len: int = 32):
    torch.set_num_threads(1)
    cfg = TinyLoopConfig()
    device = torch.device("cpu")
    per_loop, shared = build_models(cfg, device)
    tokens = torch.randint(0, cfg.vocab_size, (seq_len,), generator=torch.Generator().manual_seed(0))
    depths = default_exit_depths(seq_len, cfg.k_max)
    assert min(depths) < cfg.k_max
    return cfg, per_loop, shared, tokens, depths


def test_per_loop_naive_skip_causes_slot_length_mismatch():
    cfg, per_loop, _, tokens, depths = _fixture()
    naive = decode_sequence_per_loop(per_loop, tokens, depths, "naive_skip")
    lengths = naive["slot_lengths"]
    # Each loop slot should have one row per token only if that loop ran.
    for layer_idx in range(cfg.n_layers):
        layer_lens = [lengths[ut][layer_idx] for ut in range(cfg.k_max)]
        assert len(set(layer_lens)) > 1
        assert layer_lens[0] >= layer_lens[-1]


def test_per_loop_exit_copy_restores_length_but_drifts():
    _, per_loop, _, tokens, depths = _fixture()
    full = decode_sequence_per_loop(per_loop, tokens, depths, "full")
    copied = decode_sequence_per_loop(per_loop, tokens, depths, "copy_exit")
    full_lens = full["slot_lengths"]
    copy_lens = copied["slot_lengths"]
    assert full_lens == copy_lens
    drift = max_abs_diff(full["logits"], copied["logits"])
    assert drift > 0.0


def test_shared_kv_skip_is_exact():
    _, _, shared, tokens, depths = _fixture()
    full = decode_sequence_shared(shared, tokens, depths, skip_unused=False)
    skip = decode_sequence_shared(shared, tokens, depths, skip_unused=True)
    drift = max_abs_diff(full["logits"], skip["logits"])
    assert drift < 1e-5
    assert torch.equal(full["tokens"], skip["tokens"])
    assert full["slot_lengths"] == skip["slot_lengths"]
    assert all(length == tokens.numel() for length in skip["slot_lengths"])


def test_shared_kv_memory_and_flop_reduction():
    cfg, per_loop, shared, tokens, depths = _fixture()
    full = decode_sequence_per_loop(per_loop, tokens, depths, "full")
    skip = decode_sequence_shared(shared, tokens, depths, skip_unused=True)
    shared_full = decode_sequence_shared(shared, tokens, depths, skip_unused=False)
    kv_ratio = full["kv_bytes"] / skip["kv_bytes"]
    assert kv_ratio == 4.0
    assert skip["loops"] == sum(depths)
    assert shared_full["loops"] == tokens.numel() * cfg.k_max
    assert skip["loops"] < shared_full["loops"]


def test_demo_reports_zero_shared_drift():
    report = run_demo(seq_len=24, device="cpu", seed=42)
    assert report["per_loop_naive_length_mismatch"] is True
    assert report["per_loop_copy_max_logit_drift"] > 0.0
    assert report["shared_skip_max_logit_drift"] < 1e-5
    assert report["shared_skip_token_match"] is True
    assert report["kv_memory_reduction"] == 4.0
    assert report["skip_loops"] < report["full_loops"]
