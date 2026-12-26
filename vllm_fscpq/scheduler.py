"""Fixed-Slot Continuous Priority Queue (FS-CPQ) scheduler.

This is a self-contained decode scheduler for dynamic-looping models. It does
not require vLLM. Policies:

- ``static``: pad every request to ``k_max`` and drain the batch behind a barrier.
- ``barrier``: run each batch until its deepest request exits, then admit the next batch.
- ``fscpq``: keep ``max_slots`` occupied, refill vacated slots immediately, and
  prioritize shorter remaining loop depth with starvation aging.
- ``fscpq_res``: FS-CPQ plus a reservation floor for newly admitted requests.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable


POLICIES = ("static", "barrier", "fscpq", "fscpq_res")


@dataclass
class FSCPQConfig:
    max_slots: int = 64
    k_max: int = 4
    reservation_frac: float = 0.0
    starvation_threshold_steps: int | None = None
    policy: str = "fscpq"
    step_ms: float = 1.0
    aging_boost: float = 0.05

    def __post_init__(self) -> None:
        if self.max_slots < 1:
            raise ValueError("max_slots must be >= 1")
        if self.k_max < 1:
            raise ValueError("k_max must be >= 1")
        if not 0.0 <= self.reservation_frac < 1.0:
            raise ValueError("reservation_frac must be in [0, 1)")
        if self.policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        if self.policy == "fscpq_res" and self.reservation_frac == 0.0:
            self.reservation_frac = 0.10


@dataclass
class Request:
    request_id: int
    depth: int
    arrival_step: int = 0
    remaining: int = 0
    admit_step: int | None = None
    complete_step: int | None = None
    wait_steps: int = 0
    executed_loops: int = 0

    def __post_init__(self) -> None:
        if self.depth < 1:
            raise ValueError("depth must be >= 1")
        if self.remaining == 0:
            self.remaining = self.depth


@dataclass
class StepPlan:
    step_index: int
    slot_request_ids: list[int]
    new_request_ids: list[int]
    recycled_request_ids: list[int]
    active_slots: int
    new_frac: float


@dataclass
class _Metrics:
    completed: int = 0
    steps: int = 0
    starvation_steps: int = 0
    consecutive_starvation: int = 0
    slot_util_sum: float = 0.0
    step_latencies_ms: list[float] = field(default_factory=list)
    token_latencies_ms: list[float] = field(default_factory=list)
    executed_loops: int = 0


class FSCPQScheduler:
    """Slot-conserving scheduler for mixed-depth looped decode."""

    def __init__(self, config: FSCPQConfig | None = None) -> None:
        self.config = config or FSCPQConfig()
        self.waiting: deque[Request] = deque()
        self.hold: deque[Request] = deque()
        self.slots: list[Request | None] = [None] * self.config.max_slots
        self.completed: list[Request] = []
        self.step_index = 0
        self._metrics = _Metrics()
        self._last_plan: StepPlan | None = None
        self._barrier_open = True

    def add_request(self, request: Request | int, depth: int | None = None) -> Request:
        if isinstance(request, Request):
            req = request
        else:
            if depth is None:
                raise ValueError("depth is required when adding by request id")
            req = Request(request_id=int(request), depth=int(depth), arrival_step=self.step_index)
        if req.depth > self.config.k_max:
            raise ValueError("request depth exceeds k_max")
        if self.config.policy == "static":
            req.remaining = self.config.k_max
            req.depth = self.config.k_max
        self.waiting.append(req)
        return req

    def add_requests(self, depths: Iterable[int], start_id: int = 0) -> list[Request]:
        added = []
        for offset, depth in enumerate(depths):
            added.append(self.add_request(start_id + offset, int(depth)))
        return added

    @property
    def active_count(self) -> int:
        return sum(1 for slot in self.slots if slot is not None)

    def _reservation_floor(self) -> int:
        if self.config.policy != "fscpq_res" and self.config.reservation_frac <= 0.0:
            return 0
        if self.config.reservation_frac <= 0.0:
            return 0
        return max(1, int(round(self.config.reservation_frac * self.config.max_slots)))

    def _priority_key(self, req: Request) -> tuple[float, int, int]:
        # Shorter remaining loops first; aging lowers the score of long waiters.
        aged = req.remaining - self.config.aging_boost * req.wait_steps
        admit = req.admit_step if req.admit_step is not None else 10**9
        return (aged, admit, req.request_id)

    def _free_slot_indices(self) -> list[int]:
        return [i for i, slot in enumerate(self.slots) if slot is None]

    def _admit_from_waiting(self, limit: int) -> list[Request]:
        admitted: list[Request] = []
        free = self._free_slot_indices()
        while limit > 0 and free and self.waiting:
            req = self.waiting.popleft()
            slot_idx = free.pop(0)
            req.admit_step = self.step_index
            self.slots[slot_idx] = req
            admitted.append(req)
            limit -= 1
        return admitted

    def _recycle_or_hold(self) -> None:
        recycled = [slot for slot in self.slots if slot is not None]
        recycled.extend(self.hold)
        self.hold.clear()
        for i in range(self.config.max_slots):
            self.slots[i] = None

        recycled.sort(key=self._priority_key)
        floor = self._reservation_floor() if self.waiting else 0
        recycle_budget = self.config.max_slots - floor
        keep = recycled[:recycle_budget]
        deferred = recycled[recycle_budget:]
        for req in keep:
            free = self._free_slot_indices()
            if not free:
                deferred.append(req)
                continue
            self.slots[free[0]] = req
        self.hold.extend(deferred)

    def schedule_step(self) -> StepPlan:
        policy = self.config.policy
        new_ids: list[int] = []
        recycled_ids: list[int] = []

        if policy in {"static", "barrier"}:
            if self.active_count == 0:
                self._admit_from_waiting(self.config.max_slots)
                self._barrier_open = False
            for slot in self.slots:
                if slot is not None:
                    recycled_ids.append(slot.request_id)
        else:
            # Return held recycled tokens first, then fill remaining slots.
            held = list(self.hold)
            self.hold.clear()
            for req in held:
                free = self._free_slot_indices()
                if not free:
                    self.hold.append(req)
                    continue
                self.slots[free[0]] = req

            self._recycle_or_hold()
            floor = self._reservation_floor() if self.waiting else 0
            free_count = len(self._free_slot_indices())
            admit_budget = max(free_count, floor if self.waiting else 0)
            # Reservation may require deferring recycled tokens; _recycle_or_hold
            # already left `floor` slots free when the waiting queue is nonempty.
            admitted = self._admit_from_waiting(admit_budget)
            new_ids = [req.request_id for req in admitted]
            recycled_ids = [
                slot.request_id
                for slot in self.slots
                if slot is not None and slot.request_id not in new_ids
            ]

        active_ids = [slot.request_id for slot in self.slots if slot is not None]
        active = len(active_ids)
        new_frac = (len(new_ids) / self.config.max_slots) if self.config.max_slots else 0.0
        plan = StepPlan(
            step_index=self.step_index,
            slot_request_ids=active_ids,
            new_request_ids=new_ids,
            recycled_request_ids=recycled_ids,
            active_slots=active,
            new_frac=new_frac,
        )
        self._last_plan = plan
        return plan

    def complete_step(self, executed_ids: Iterable[int] | None = None) -> list[Request]:
        if self._last_plan is None:
            raise RuntimeError("schedule_step() must be called before complete_step()")
        plan = self._last_plan
        executed = set(executed_ids) if executed_ids is not None else set(plan.slot_request_ids)
        finished: list[Request] = []

        for i, slot in enumerate(self.slots):
            if slot is None or slot.request_id not in executed:
                continue
            slot.remaining -= 1
            slot.executed_loops += 1
            self._metrics.executed_loops += 1
            if slot.remaining <= 0:
                slot.complete_step = self.step_index + 1
                finished.append(slot)
                self.slots[i] = None

        # Age waiters and held recycled requests.
        for req in list(self.waiting) + list(self.hold):
            req.wait_steps += 1

        self._metrics.completed += len(finished)
        self._metrics.steps += 1
        self._metrics.slot_util_sum += plan.active_slots / self.config.max_slots
        self._metrics.step_latencies_ms.append(self.config.step_ms)
        for req in finished:
            latency_steps = (req.complete_step or 0) - req.arrival_step
            self._metrics.token_latencies_ms.append(latency_steps * self.config.step_ms)
            self.completed.append(req)

        waiting_new = len(self.waiting) > 0
        threshold = self.config.reservation_frac if self.config.reservation_frac > 0 else 0.10
        starving = waiting_new and plan.new_frac < threshold and self.config.policy in {
            "fscpq",
            "fscpq_res",
        }
        if starving:
            self._metrics.consecutive_starvation += 1
        else:
            self._metrics.consecutive_starvation = 0
        min_run = self.config.starvation_threshold_steps or 1
        if starving and self._metrics.consecutive_starvation >= min_run:
            self._metrics.starvation_steps += 1

        self.step_index += 1
        self._last_plan = None
        if self.config.policy in {"static", "barrier"} and self.active_count == 0:
            self._barrier_open = True
        return finished

    def has_work(self) -> bool:
        return bool(self.waiting or self.hold or self.active_count)

    def run_until_idle(self, max_steps: int = 1_000_000) -> dict[str, float | int]:
        steps = 0
        while self.has_work():
            if steps >= max_steps:
                raise RuntimeError("scheduler exceeded max_steps")
            self.schedule_step()
            self.complete_step()
            steps += 1
        return self.metrics()

    def metrics(self) -> dict[str, float | int]:
        steps = max(self._metrics.steps, 1)
        total_ms = sum(self._metrics.step_latencies_ms)
        tok_lat = sorted(self._metrics.token_latencies_ms)
        step_lat = sorted(self._metrics.step_latencies_ms)

        def pct(values: list[float], q: float) -> float:
            if not values:
                return 0.0
            idx = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
            return float(values[idx])

        completed = self._metrics.completed
        throughput = (completed / (total_ms / 1000.0)) if total_ms > 0 else 0.0
        return {
            "policy": self.config.policy,
            "completed": completed,
            "steps": self._metrics.steps,
            "throughput_tok_s": throughput,
            "step_p99_ms": pct(step_lat, 0.99),
            "token_p99_ms": pct(tok_lat, 0.99),
            "token_mean_ms": (sum(tok_lat) / len(tok_lat)) if tok_lat else 0.0,
            "starvation_steps": self._metrics.starvation_steps,
            "active_slot_utilization": self._metrics.slot_util_sum / steps,
            "executed_loops": self._metrics.executed_loops,
            "max_slots": self.config.max_slots,
            "k_max": self.config.k_max,
            "reservation_frac": self.config.reservation_frac,
        }
