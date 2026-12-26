# Loop-Shared KV: exact early-exit skipping for looped transformers

This note records the KV-cache bottleneck in `ByteDance/Ouro-2.6B` and the Loop-Shared KV layout that makes true early-exit loop skipping exact.

## The Ouro-2.6B bottleneck

`ByteDance/Ouro-2.6B` is a 48-layer looped transformer with `total_ut_steps = 4`. In the public `modeling_ouro.py` source:

1. `OuroModel.forward` runs every Universal Transformer loop unconditionally:

```python
for current_ut in range(self.total_ut_steps):
    for decoder_layer in self.layers[: self.config.num_hidden_layers]:
        hidden_states = decoder_layer(..., current_ut=current_ut, ...)
    hidden_states = self.norm(hidden_states)
    hidden_states_list.append(hidden_states)
    gate_list.append(self.early_exit_gate(hidden_states))
```

The early-exit gate only *selects* which loop's hidden state is used for the logits. The GPU still executes all 4 loops.

2. Each attention layer writes a **separate KV-cache slot per loop step**:

```python
key_states, value_states = past_key_value.update(
    key_states,
    value_states,
    current_ut * self.config.num_hidden_layers + self.layer_idx,
    cache_kwargs,
)
```

`OuroModel.forward` sizes `UniversalTransformerCache` to `num_hidden_layers * total_ut_steps`. For Ouro-2.6B that is `48 * 4 = 192` independent KV slots.

## Why naive skipping is not exact

Decode attention at loop step `k'` reads only slot `k'`. If token `t` exits at step `k < 4`:

- **Naive skip.** Steps `k+1 ... 4` are never run, so slots `k+1 ... 4` never receive token `t`'s key/value. A later token that is still looping at step `k' > k` then attends to a cache whose sequence length is missing token `t`. That is a KV-length mismatch, not a valid causal decode.
- **Exit-step copy.** Copying step `k`'s KV into slots `k+1 ... 4` restores length alignment, but those deeper slots now hold the wrong vectors. Step-`k'` queries were trained against step-`k'` keys/values, not a replay of step `k`. The next-token logits drift relative to full 4-step compute.

Either repair keeps the 192-slot layout, so KV memory stays `K_max` times a single-pass cache.

## Loop-Shared KV

Loop-Shared KV keeps **one canonical KV entry per layer per token**:

- Every recurrent UT step of a layer reads that same shared slot.
- The slot is written once, from the hidden state at the token's exit step (or from a cross-loop projection of the exit state).
- After the write, unused loops `k+1 ... K_max` can be skipped. Later tokens still see a complete, aligned cache of length `L`, because every finished token contributed exactly one KV row.

Two equivalent write rules both work:

1. **Shared slot per layer.** All UT steps of layer `ℓ` attend to `KV[ℓ]`. The exit step writes `KV[ℓ]`.
2. **Cross-loop projection.** The exit hidden state is projected to a canonical key/value that every later loop reads.

Because the cache no longer depends on unexecuted deeper loops, skipping those loops does not change any later attention read. Logits and greedy tokens stay identical to a reference run that still executes the unused loops but writes the same exit-step KV. Drift is numerical roundoff only.

## Memory and compute

For sequence length `L`, `L_loop` layers, and per-token KV size `d_kv` bytes per layer:

- Per-loop Ouro cache: `M_full = K_max * L * L_loop * d_kv` (192 slots on Ouro-2.6B).
- Loop-Shared KV: `M_shared = L * L_loop * d_kv`.
- Reduction: `K_max×`, which is **4×** for Ouro-2.6B.

Early exit then also drops unused loop FLOPs: a token that exits at step `k` runs `k` loops instead of `K_max`.

## What this repository demonstrates

`shared_kv_demo.py` is a small randomly initialized looped transformer, not Ouro-2.6B. It implements both cache layouts so the failure modes and the exact shared-KV skip can be checked on CPU or CUDA with no weight download:

- `PerLoopKVLoopedTransformer`: Ouro-style per-loop slots; naive skip misaligns lengths; exit-step copy restores length but drifts.
- `SharedKVLoopedTransformer`: one shared slot per layer, written at the exit step; true skipping matches the full-loop reference token-for-token.

This is an engineering proof-of-concept for the cache invariant. It is not a retrained Ouro checkpoint and not a multi-node serving result.
