"""Bound one FIFO of shared actor reads across fresh ScheduledReader windows.

The caller supplies the clock, cancellation-aware wait, verification and full
serial writer history. No worker, model, persistence or retry starts here.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from struct import Struct
from threading import Event, Lock
from typing import Any

from src.app.resource_sharing import ResourceSharedRuntime
from src.app.scheduled_serving import (
    ArrivalSchedule,
    ScheduledRead,
    ScheduledReader,
    ScheduledServingIncomplete,
    ScheduledSummary,
    _tails,
)
from src.core.actor_ports import VersionedPrediction
from src.core.experience import require_identifier, require_tick
from src.core.serving_latency import NativeCallTiming

_ROW = Struct("<QQBB")
_MAX_TICK = 2**64 - 1
_CLOSED, _RETURNED, _VERIFIED, _UNKNOWN = 1, 2, 4, 8


@dataclass(frozen=True)
class SegmentPlan:
    """The first window fixes the cadence, all deadlines and the per-window bound."""

    first: ArrivalSchedule
    count: int
    versions: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.first) is not ArrivalSchedule:
            raise ValueError("expected an exact first arrival schedule")
        self.first.__post_init__()
        require_tick(self.count, "global count")
        if not self.first.count <= self.count <= 8 * self.first.count:
            raise ValueError("require one through eight bounded segments")
        if type(self.versions) is not tuple or not 1 <= len(self.versions) <= 16:
            raise ValueError("require a bounded version table")
        for version in self.versions:
            require_identifier(version, "expected actor version")
            if len(version) > 256:
                raise ValueError("oversized actor version")
        if len(set(self.versions)) != len(self.versions):
            raise ValueError("actor versions must be unique")
        if self.first.stop_ns > _MAX_TICK or self.due(self.count - 1) >= self.first.stop_ns:
            raise ValueError("global arrivals exceed the original stop or clock width")

    def due(self, index: int) -> int:
        return self.first.origin_ns + index * self.first.period_ns

    @property
    def byte_limit(self) -> int:
        return self.count * _ROW.size

    def segment(self, ordinal: int) -> ArrivalSchedule:
        require_tick(ordinal, "segment")
        offset = ordinal * self.first.count
        if offset >= self.count:
            raise ValueError("segment outside the plan")
        return replace(
            self.first, origin_ns=self.due(offset), count=min(self.first.count, self.count - offset)
        )


@dataclass(frozen=True)
class PackedReads:
    """Detached prefix. Keep the plan and possible terminal version with the bytes."""

    plan: SegmentPlan
    packed: bytes
    unexpected_version: str | None

    @property
    def unattempted(self) -> int:
        return self.plan.count - len(self.packed) // _ROW.size

    def reads(self) -> Iterator[ScheduledRead]:
        for index, (start, end, code, flags) in enumerate(_ROW.iter_unpack(self.packed)):
            version = self.plan.versions[code - 1] if code else None
            if flags & _UNKNOWN:
                version = self.unexpected_version
            yield ScheduledRead(
                index,
                self.plan.due(index),
                start,
                end if flags & _CLOSED else None,
                bool(flags & _RETURNED),
                version,
                bool(flags & _VERIFIED),
            )


class SegmentedIncomplete(RuntimeError):
    def __init__(self, ledger: PackedReads):
        super().__init__("segmented service stopped before a verified completion")
        self.ledger = ledger


@dataclass(frozen=True)
class GlobalIntersections:
    arrivals: ScheduledSummary
    native_indices: tuple[int, ...]
    intersections: int
    intersection_ns: int


def _append(data: bytearray, plan: SegmentPlan, rows: tuple[ScheduledRead, ...]) -> str | None:
    unexpected = None
    for row in rows:
        flags = _CLOSED if row.end_ns is not None else 0
        flags |= _RETURNED if row.returned else 0
        flags |= _VERIFIED if row.verified else 0
        code = 0
        if row.actor_version in plan.versions:
            code = plan.versions.index(row.actor_version) + 1
        elif row.actor_version is not None:
            # Only a refused final attempt can need a version outside the table.
            flags |= _UNKNOWN
            unexpected = row.actor_version
        data.extend(_ROW.pack(row.start_ns, row.end_ns or 0, code, flags))
    return unexpected


class SegmentedReader:
    """Single-use coordinator. Each child still enters the original serving gate."""

    def __init__(
        self,
        plan: SegmentPlan,
        *,
        clock: Callable[[], int],
        wait: Callable[[Event, int], None],
    ) -> None:
        if type(plan) is not SegmentPlan or not callable(clock) or not callable(wait):
            raise ValueError("requires a segment plan, monotonic clock and waiter")
        self._plan = replace(plan, first=replace(plan.first))
        self._clock, self._wait = clock, wait
        self._previous = 0
        self._stop = Event()
        self._claim = Lock()
        self._active: ScheduledReader | None = None
        self._complete: PackedReads | None = None

    def __copy__(self) -> "SegmentedReader":
        # A shallow alias must wake the current child, including after rollover.
        return self

    def cancel(self) -> None:
        self._stop.set()
        active = self._active
        if active is not None:
            active.cancel()

    def _now(self) -> int:
        value = self._clock()
        require_tick(value, "segmented clock")
        if not self._previous <= value <= _MAX_TICK:
            raise ValueError("clock reversed or exceeded its storage width")
        self._previous = value
        return value

    def run(
        self,
        shared: ResourceSharedRuntime,
        features: Any,
        *,
        verify: Callable[[int, VersionedPrediction], bool],
    ) -> PackedReads:
        if type(shared) is not ResourceSharedRuntime or not callable(verify):
            raise ValueError("requires the shared runtime and a prediction check")
        if not self._claim.acquire(blocking=False):
            raise ValueError("segmented reader already spent")
        plan = self._plan
        data = bytearray()

        def check(index: int, prediction: VersionedPrediction) -> bool:
            if prediction.actor_version not in plan.versions:
                raise ValueError("undeclared actor version")
            return verify(offset + index, prediction)

        # The prior window's local index, clock and cancellation flag must not
        # reset the global cadence or grant another prediction allowance.
        for offset in range(0, plan.count, plan.first.count):
            schedule = plan.segment(offset // plan.first.count)
            self._active = ScheduledReader(schedule, clock=self._now, wait=self._wait)
            if self._stop.is_set():
                self._active.cancel()
            try:
                rows = self._active.run(shared, features, verify=check)
            except ScheduledServingIncomplete as failure:
                last = _append(data, plan, failure.reads)
                ledger = PackedReads(plan, bytes(data), last)
                raise SegmentedIncomplete(ledger) from failure.__cause__
            finally:
                self._active = None
            _append(data, plan, rows)
            del rows
        self._complete = PackedReads(plan, bytes(data), None)
        return self._complete

    def summarize(self, calls: tuple[NativeCallTiming, ...]) -> GlobalIntersections:
        """Join one complete FIFO with one serial writer after both have stopped."""
        if self._complete is None:
            raise ValueError("requires a complete segmented reader")
        if type(calls) is not tuple or len(calls) > 4096:
            raise ValueError("requires bounded native intervals")
        previous = 0
        for call in calls:
            if type(call) is not NativeCallTiming:
                raise ValueError("expected native call timing")
            call.__post_init__()
            if not call.completed or not previous <= call.start_ns <= call.end_ns <= _MAX_TICK:
                raise ValueError("requires complete, ordered serial native intervals")
            previous = call.end_ns
        return _join(self._complete, calls)


def _join(ledger: PackedReads, calls: tuple[NativeCallTiming, ...]) -> GlobalIntersections:
    delays, service, responses, busy = [], [], [], []
    missed, overlaps = [], []
    native: list[int] = []
    cursor = intersections = duration = 0
    for read in ledger.reads():
        assert read.end_ns is not None
        delays.append(read.start_ns - read.due_ns)
        service.append(read.end_ns - read.start_ns)
        responses.append(read.end_ns - read.due_ns)
        if responses[-1] > ledger.plan.first.response_budget_ns:
            missed.append(read.index)
        # Serial, half-open intervals. A writer may span a segment boundary
        # and a single read may intersect several distinct calls.
        hit = False
        while cursor < len(calls) and calls[cursor].start_ns < read.end_ns:
            call = calls[cursor]
            width = min(call.end_ns, read.end_ns) - max(call.start_ns, read.start_ns)
            if width > 0:
                hit = True
                intersections += 1
                duration += width
                if not native or native[-1] != cursor:
                    native.append(cursor)
            if call.end_ns > read.end_ns:
                break
            cursor += 1
        if hit:
            overlaps.append(read.index)
            busy.append(service[-1])
    return GlobalIntersections(
        ScheduledSummary(
            _tails(delays),
            _tails(service),
            _tails(responses),
            tuple(missed),
            tuple(overlaps),
            _tails(busy),
        ),
        tuple(native),
        intersections,
        duration,
    )
