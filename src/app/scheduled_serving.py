"""Pace one shared actor reader independently of the adaptation worker.

The caller owns worker lifetimes, the common monotonic clock and the writer.
No threads, training calls or requests start at import or construction.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import Event, Lock
from time import perf_counter_ns
from typing import Any

from src.app.resource_sharing import ResourceSharedRuntime
from src.core.actor_ports import VersionedPrediction
from src.core.experience import require_identifier, require_tick
from src.core.serving_latency import NativeCallTiming

_MAX_COUNT = 4096
_MAX_SPAN = 3_600_000_000_000


@dataclass(frozen=True)
class ArrivalSchedule:
    origin_ns: int
    period_ns: int
    count: int
    response_budget_ns: int
    stop_ns: int

    def __post_init__(self):
        for value in (
            self.origin_ns,
            self.period_ns,
            self.count,
            self.response_budget_ns,
            self.stop_ns,
        ):
            require_tick(value, "arrival schedule")
        if not (
            1 <= self.count <= _MAX_COUNT
            and 1 <= self.period_ns <= _MAX_SPAN
            and 1 <= self.response_budget_ns <= _MAX_SPAN
            and self.origin_ns + (self.count - 1) * self.period_ns < self.stop_ns
            and self.stop_ns - self.origin_ns <= _MAX_SPAN
        ):
            raise ValueError("invalid or excessive arrival schedule")


@dataclass(frozen=True)
class ScheduledRead:
    index: int
    due_ns: int
    start_ns: int
    end_ns: int | None
    returned: bool
    actor_version: str | None
    verified: bool


class ScheduledServingIncomplete(RuntimeError):
    def __init__(self, schedule, reads):
        super().__init__("scheduled reader stopped before a verified completion")
        self.schedule = schedule
        self.reads = tuple(reads)
        self.unattempted = schedule.count - len(reads)


@dataclass(frozen=True)
class ArrivalTails:
    count: int
    p50_ns: int | None
    p95_ns: int | None
    p99_ns: int | None
    max_ns: int | None


def _tails(values: list[int]) -> ArrivalTails:
    if not values:
        return ArrivalTails(0, None, None, None, None)
    values.sort()
    n = len(values)

    def rank(percent):
        return values[(n * percent - 1) // 100]

    return ArrivalTails(n, rank(50), rank(95), rank(99), values[-1])


@dataclass(frozen=True)
class ScheduledSummary:
    start_delay: ArrivalTails
    service: ArrivalTails
    response: ArrivalTails
    missed_indices: tuple[int, ...]
    overlapping_indices: tuple[int, ...]
    overlapping_service: ArrivalTails


def _wait(stop: Event, duration_ns: int) -> None:
    stop.wait(duration_ns / 1e9)


class ScheduledReader:
    """Single-use, serial FIFO reader with a cancellation-aware absolute schedule."""

    def __init__(
        self,
        schedule: ArrivalSchedule,
        *,
        clock: Callable[[], int] = perf_counter_ns,
        wait: Callable[[Event, int], None] = _wait,
    ):
        if type(schedule) is not ArrivalSchedule or not callable(clock) or not callable(wait):
            raise ValueError("requires an arrival schedule, monotonic clock and waiter")
        self._schedule = replace(schedule)
        self._clock, self._wait = clock, wait
        self._cancel = Event()
        self._claim = Lock()
        self._reads: tuple[ScheduledRead, ...] | None = None

    def cancel(self) -> None:
        """Wake an idle reader. An already admitted prediction cannot be interrupted."""
        self._cancel.set()

    def run(
        self,
        shared: ResourceSharedRuntime,
        features: Any,
        *,
        verify: Callable[[int, VersionedPrediction], bool],
    ) -> tuple[ScheduledRead, ...]:
        if type(shared) is not ResourceSharedRuntime or not callable(verify):
            raise ValueError("requires a shared runtime and prediction check")
        # Deliberately never release the claim, including after failed or nested calls.
        if not self._claim.acquire(blocking=False):
            raise ValueError("scheduled reader already spent")
        schedule = self._schedule
        reads: list[ScheduledRead] = []
        previous = 0

        def now():
            nonlocal previous
            value = self._clock()
            require_tick(value, "serving clock")
            if value < previous:
                raise ValueError("serving clock moved backwards")
            previous = value
            return value

        def guard(value):
            if self._cancel.is_set() or value >= schedule.stop_ns:
                raise TimeoutError("reader cancelled or out of time")

        try:
            for index in range(schedule.count):
                due = schedule.origin_ns + index * schedule.period_ns
                current = now()
                guard(current)
                if schedule.stop_ns - current > _MAX_SPAN:
                    raise ValueError("reader horizon exceeds one hour")
                if current < due:
                    self._wait(self._cancel, due - current)
                end = version = None
                returned = verified = False
                start = now()
                guard(start)
                if start < due:
                    raise ValueError("waiter returned before the scheduled arrival")
                try:
                    try:
                        result = shared.predict(features)
                    except Exception:
                        # Preserve a failed prediction even if its closing clock also fails.
                        try:
                            end = now()
                        except Exception:
                            end = None
                        raise
                    returned = True
                    end = now()
                    if type(result) is not VersionedPrediction:
                        raise ValueError("missing shared actor prediction")
                    require_identifier(result.actor_version, "served actor version")
                    if len(result.actor_version) > 256:
                        raise ValueError("oversized actor version")
                    version = result.actor_version
                    guard(end)
                    verified = verify(index, result) is True
                    if not verified:
                        raise ValueError("served prediction failed verification")
                    guard(now())
                finally:
                    reads.append(ScheduledRead(index, due, start, end, returned, version, verified))
        except Exception as error:
            raise ScheduledServingIncomplete(schedule, reads) from error
        self._reads = tuple(reads)
        return self._reads

    def summarize(self, calls: tuple[NativeCallTiming, ...]) -> ScheduledSummary:
        """After joining both sides, intersect service intervals with one serial writer."""
        if self._reads is None:
            raise ValueError("no complete scheduled reader")
        if type(calls) is not tuple or len(calls) > _MAX_COUNT:
            raise ValueError("requires bounded native intervals")
        previous_end = 0
        for call in calls:
            if type(call) is not NativeCallTiming:
                raise ValueError("expected native call timing")
            call.__post_init__()
            if not call.completed or call.start_ns < previous_end:
                raise ValueError("requires complete time-ordered serial native calls")
            previous_end = call.end_ns

        delays, service, responses = [], [], []
        missed, overlapping, durations = [], [], []
        cursor = 0
        for read in self._reads:
            assert read.end_ns is not None
            delays.append(read.start_ns - read.due_ns)
            service.append(read.end_ns - read.start_ns)
            responses.append(read.end_ns - read.due_ns)
            if responses[-1] > self._schedule.response_budget_ns:
                missed.append(read.index)
            # The writer's block numbering has no relation to this reader's cadence.
            while cursor < len(calls):
                call = calls[cursor]
                if call.end_ns <= read.start_ns or call.end_ns == call.start_ns:
                    cursor += 1
                    continue
                if call.start_ns < read.end_ns and read.start_ns < read.end_ns:
                    overlapping.append(read.index)
                    durations.append(service[-1])
                break
        return ScheduledSummary(
            _tails(delays),
            _tails(service),
            _tails(responses),
            tuple(missed),
            tuple(overlapping),
            _tails(durations),
        )
