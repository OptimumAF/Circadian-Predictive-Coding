"""Arithmetic declaration for a proposed longer feedback simulation, no execution."""

from dataclasses import dataclass, fields
from typing import Any

MS = 1_000_000
SECOND = 1_000 * MS
BURSTS = ((17, 48), (145, 176), (273, 304), (401, 432))


@dataclass(frozen=True, slots=True)
class Chunk:
    first_slot: int
    slots: int
    offset_ns: int


@dataclass(frozen=True, slots=True)
class Packet:
    number: int
    observation_tick: int
    label_tick: int
    deferred_tick: int
    guard_due: bool
    publish_eligible: bool
    flip_new: bool
    flip_old: bool

    def later_opportunity(self, tick: int, reason: str | None) -> int | None:
        """Only for a reconciled first label poll. Never reschedule a later refusal."""
        if type(tick) is not int or tick != self.label_tick:
            raise ValueError("expected first label poll")
        if reason is None:
            return None
        if type(reason) is not str or reason != "serving_active":
            raise ValueError("terminal deferral")
        return self.deferred_tick


@dataclass(frozen=True, slots=True)
class Costs:
    scheduled_reads: int
    ordinary_decisions: int
    conditional_decisions: int
    max_decisions: int
    native_updates: int
    train_rows: int
    train_payload_bytes: int
    guards: int
    guard_calls: int
    prediction_calls: int
    prediction_rows: int
    adverse_new_inversions: int
    adverse_old_inversions: int


@dataclass(frozen=True, slots=True)
class Schedule:
    chunks: tuple[Chunk, ...]
    packets: tuple[Packet, ...]
    period_ns: int = 9_975_000
    response_budget_ns: int = 40 * MS
    writer_offset_ns: int = 80 * MS
    tick_ns: int = 25 * MS
    publish_by_ns: int = 311 * SECOND
    rollback_ns: int = 314 * SECOND
    tail_ns: int = 320 * SECOND
    reader_stop_ns: int = 324 * SECOND
    join_by_ns: int = 326 * SECOND
    repeats: int = 1024

    def slot_ns(self, slot: int) -> int:
        if type(slot) is not int or not 0 <= slot < 32_000:
            raise ValueError("invalid global reader slot")
        return slot * self.period_ns

    def writer_ns(self, tick: int) -> int:
        if type(tick) is not int or not 0 <= tick <= self.packets[-1].deferred_tick:
            raise ValueError("invalid feedback tick")
        return self.writer_offset_ns + tick * self.tick_ns

    @property
    def costs(self) -> Costs:
        """Per-arm maxima. Inversions apply only to the adverse arm."""
        slots = sum(c.slots for c in self.chunks)
        count = len(self.packets)
        rows = count * self.repeats * 4
        guards = sum(p.guard_due for p in self.packets)
        guard_calls = 4 * guards
        # Two fingerprints and four detached endpoint checks at most.
        return Costs(
            scheduled_reads=slots,
            ordinary_decisions=2 * count,
            conditional_decisions=count,
            max_decisions=3 * count,
            native_updates=count,
            train_rows=rows,
            train_payload_bytes=rows * 3 * 8,
            guards=guards,
            guard_calls=guard_calls,
            prediction_calls=slots + guard_calls + 2 + 4,
            prediction_rows=4 * slots + 2 * guard_calls + 2 * 4 + 4 * 8,
            adverse_new_inversions=2 * self.repeats * sum(p.flip_new for p in self.packets),
            adverse_old_inversions=self.repeats * sum(p.flip_old for p in self.packets),
        )


def _packet(number: int) -> Packet:
    observed = 24 * (number - 1)
    arrived = observed + (2, 4, 6)[(number - 1) % 3]
    burst = any(start <= number <= end for start, end in BURSTS)
    return Packet(
        number,
        observed,
        arrived,
        arrived + 4,
        number % 8 == 0,
        number == 512,
        burst,
        not burst and number % 11 == 0,
    )


def _schedule() -> Schedule:
    return Schedule(
        tuple(Chunk(i * 4000, 4000, i * 39_900_000_000) for i in range(8)),
        tuple(_packet(i) for i in range(1, 513)),
    )


def _require_exact(actual: Any, expected: Any) -> None:
    # Dataclass equality alone permits True == 1 and 1.0 == 1.
    if type(actual) is not type(expected):
        raise ValueError("schedule field type differs")
    if type(expected) is tuple:
        if len(actual) != len(expected):
            raise ValueError("schedule length differs")
        for left, right in zip(actual, expected):
            _require_exact(left, right)
    elif type(expected) in (int, bool):
        if actual != expected:
            raise ValueError("schedule value differs")
    else:
        for field in fields(expected):
            _require_exact(getattr(actual, field.name), getattr(expected, field.name))


def validate_schedule(schedule: Schedule) -> Costs:
    """Accept only the declared offsets and work before binding a reader origin."""
    _require_exact(schedule, _schedule())
    for chunk in schedule.chunks:
        if chunk.offset_ns != schedule.slot_ns(chunk.first_slot):
            raise ValueError("chunk origin differs from global cadence")
    last = schedule.writer_ns(schedule.packets[-1].deferred_tick)
    last_response = schedule.slot_ns(31_999) + schedule.response_budget_ns
    if not (
        last
        < schedule.publish_by_ns
        < schedule.rollback_ns
        < last_response
        < schedule.tail_ns
        < schedule.reader_stop_ns
        < schedule.join_by_ns
    ):
        raise ValueError("invalid publication or reader tail")
    return schedule.costs


SCHEDULE = _schedule()
