"""vLLM general-plugin registration for the FS-CPQ scheduler.

``register()`` is safe to call when vLLM is not installed. When vLLM is
present, the adapter is published for custom-scheduler injection via::

    --scheduler-cls vllm_fscpq.plugin:VLLMFSCPQSchedulerAdapter
"""

from __future__ import annotations

from typing import Any

from .scheduler import FSCPQConfig, FSCPQScheduler, Request

_REGISTERED = False
_VLLM_INFO: dict[str, Any] = {"available": False, "version": None, "hooked": False}


def vllm_status() -> dict[str, Any]:
    try:
        import vllm  # type: ignore
    except Exception:
        return {"available": False, "version": None, "hooked": False}
    version = getattr(vllm, "__version__", None)
    return {"available": True, "version": version, "hooked": _REGISTERED}


class VLLMFSCPQSchedulerAdapter:
    """Thin adapter around :class:`FSCPQScheduler` for vLLM custom schedulers.

    vLLM V0/V1 scheduler constructors differ across releases. This adapter
    accepts arbitrary constructor arguments, keeps an internal FS-CPQ engine,
    and exposes the small step API used by the standalone benchmark. Engine
    code can inject it with ``--scheduler-cls``.
    """

    def __init__(self, *args: Any, config: FSCPQConfig | None = None, **kwargs: Any) -> None:
        self.vllm_args = args
        self.vllm_kwargs = kwargs
        policy = kwargs.get("policy", "fscpq")
        max_slots = int(kwargs.get("max_num_seqs", kwargs.get("max_slots", 64)))
        reservation_frac = float(kwargs.get("reservation_frac", 0.0))
        k_max = int(kwargs.get("k_max", 4))
        self.config = config or FSCPQConfig(
            max_slots=max_slots,
            k_max=k_max,
            reservation_frac=reservation_frac,
            policy=policy,
        )
        self.engine = FSCPQScheduler(self.config)
        self._vllm_scheduler = self._maybe_wrap_native_scheduler()

    def _maybe_wrap_native_scheduler(self) -> Any | None:
        try:
            from vllm.core.scheduler import Scheduler as V0Scheduler  # type: ignore
        except Exception:
            V0Scheduler = None
        try:
            from vllm.v1.core.sched.scheduler import Scheduler as V1Scheduler  # type: ignore
        except Exception:
            V1Scheduler = None
        for cls in (V1Scheduler, V0Scheduler):
            if cls is None:
                continue
            try:
                return cls(*self.vllm_args, **self.vllm_kwargs)
            except Exception:
                continue
        return None

    def add_request(self, request: Request | int, depth: int | None = None) -> Request:
        return self.engine.add_request(request, depth)

    def schedule_step(self):
        return self.engine.schedule_step()

    def complete_step(self, executed_ids=None):
        return self.engine.complete_step(executed_ids)

    def metrics(self):
        return self.engine.metrics()

    def schedule(self, *args: Any, **kwargs: Any) -> Any:
        """Delegate to a native vLLM scheduler when one could be constructed."""
        if self._vllm_scheduler is not None and hasattr(self._vllm_scheduler, "schedule"):
            return self._vllm_scheduler.schedule(*args, **kwargs)
        return self.engine.schedule_step()


def register() -> dict[str, Any]:
    """Entry point for ``vllm.general_plugins``.

    Never raises if vLLM is missing or its plugin interfaces have moved.
    """
    global _REGISTERED
    status = vllm_status()
    if not status["available"]:
        _REGISTERED = False
        return {
            "registered": False,
            "reason": "vllm is not installed",
            "adapter": "vllm_fscpq.plugin:VLLMFSCPQSchedulerAdapter",
        }

    hooked = False
    version = status["version"]
    # Best-effort registration against known vLLM plugin/scheduler registries.
    for module_name, attr in (
        ("vllm.plugins", "register_scheduler"),
        ("vllm.v1.core.sched", "register_scheduler"),
    ):
        try:
            module = __import__(module_name, fromlist=[attr])
            registrar = getattr(module, attr, None)
            if callable(registrar):
                registrar("fscpq", VLLMFSCPQSchedulerAdapter)
                hooked = True
        except Exception:
            continue

    _REGISTERED = True
    _VLLM_INFO.update({"available": True, "version": version, "hooked": hooked})
    return {
        "registered": True,
        "vllm_version": version,
        "hooked_native_registry": hooked,
        "adapter": "vllm_fscpq.plugin:VLLMFSCPQSchedulerAdapter",
        "hint": "Pass --scheduler-cls vllm_fscpq.plugin:VLLMFSCPQSchedulerAdapter",
    }
