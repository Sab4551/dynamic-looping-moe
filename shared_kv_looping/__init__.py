"""Loop-Shared KV proof-of-concept for exact early-exit looping."""

from .shared_kv_demo import (
    PerLoopKVLoopedTransformer,
    SharedKVLoopedTransformer,
    TinyLoopConfig,
    run_demo,
)

__all__ = [
    "PerLoopKVLoopedTransformer",
    "SharedKVLoopedTransformer",
    "TinyLoopConfig",
    "run_demo",
]
