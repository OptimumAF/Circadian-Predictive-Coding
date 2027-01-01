"""Reconcile a guarded writer's scalar ledger before detached assessment."""

from scripts.feedback_packet_cycle import CycleWork
from scripts.feedback_packet_writer import _CANDIDATE, _SOURCE, _scheduled_identity, PacketTiming
from scripts.feedback_train_blocks import BLOCK_ROWS, FULL_ROWS, PAIR_BYTES, RestorationWork
from scripts.long_feedback_schedule import SCHEDULE, Packet
from src.core.experience import AppliedExperience, require_tick
from src.core.learner_ports import TrainingDiagnostic


def _stamp(value: int | None, floor: int) -> int:
    if type(value) is not int or value < floor:
        raise ValueError("missing or early feedback boundary")
    return value


def _poll(packet: Packet, timing: PacketTiming, prior_ns: int, origin_ns: int) -> tuple[int, int]:
    """The first wake may be late. Each later delay starts at the observed return."""
    due = SCHEDULE.writer_ns(packet.observation_tick)
    wake = _stamp(timing.observation_wake_ns, max(prior_ns, origin_ns + due))
    observed = _stamp(timing.observation_return_ns, wake)
    label_due = SCHEDULE.writer_ns(packet.label_tick)
    label = _stamp(timing.label_wake_ns, observed + (label_due - due))
    returned = _stamp(timing.first_poll_return_ns, label)
    later = packet.later_opportunity(packet.label_tick, timing.first_deferred_reason)
    if timing.second_deferred_reason is not None:
        raise ValueError("no committed update after a second deferral")
    if later is None:
        if timing.deferred_wake_ns is not None or timing.second_poll_return_ns is not None:
            raise ValueError("unexpected deferred feedback work")
        return packet.label_tick, returned
    interval = SCHEDULE.writer_ns(later) - label_due
    deferred = _stamp(timing.deferred_wake_ns, returned + interval)
    return later, _stamp(timing.second_poll_return_ns, deferred)


def _totals(work: CycleWork, number: int, deferred: int) -> None:
    restoration = work.restoration
    if type(restoration) is not RestorationWork:
        raise ValueError("missing restoration ledger")
    charges = (
        work.completed,
        work.sink_attempted,
        work.sink_returned,
        work.admitted,
        restoration.charged,
        restoration.attempted,
        restoration.returned,
    )
    if any(type(count) is not int or count != number for count in charges):
        raise ValueError("feedback update counts disagree with the prefix")
    if (
        type(work.deferrals) is not int
        or work.deferrals != deferred
        or type(work.decisions) is not int
        or work.decisions != 2 * number + deferred
    ):
        raise ValueError("feedback decisions disagree with the recorded polls")
    rows, size = restoration.charged_rows, restoration.charged_bytes
    if (
        type(rows) is not int
        or rows != FULL_ROWS * number
        or type(size) is not int
        or size * BLOCK_ROWS != rows * PAIR_BYTES
    ):
        raise ValueError("inconsistent TRAIN restoration geometry")


def _check_receipt(packet: Packet, tick: int, row: AppliedExperience) -> tuple[str, str]:
    if type(row) is not AppliedExperience or type(row.diagnostic) is not TrainingDiagnostic:
        raise ValueError("expected a committed TRAIN receipt")
    _, key, event = _scheduled_identity(packet)
    fields = (
        (row.sample_id, key[1]),
        (row.episode_id, key[0]),
        (row.event_id, event),
        (row.actor_version, _SOURCE),
        (row.learner_version, _CANDIDATE),
        (row.observed_at, packet.observation_tick),
        (row.arrived_at, packet.label_tick),
        (row.applied_at, tick),
        (row.update_number, packet.number),
    )
    if any(type(value) is not type(expected) or value != expected for value, expected in fields):
        raise ValueError("unexpected TRAIN identity, revision or logical clock")
    return key


def checked_prefix(
    number: int, work: CycleWork, *, origin_ns: int = 0
) -> tuple[int, frozenset[tuple[str, str]]]:
    """Return the latest committed logical tick and the original TRAIN keys."""
    require_tick(origin_ns, "writer origin")
    packets = SCHEDULE.packets
    if (
        type(number) is not int
        or not 1 <= number <= len(packets)
        or not packets[number - 1].guard_due
    ):
        raise ValueError("expected a scheduled guard boundary")
    if (
        type(work) is not CycleWork
        or work.terminal is not True
        or type(work.applied) is not tuple
        or len(work.applied) != number
        or type(work.timings) is not tuple
        or len(work.timings) != len(packets)
        or any(type(timing) is not PacketTiming for timing in work.timings)
    ):
        raise ValueError("expected the complete committed prefix at the guard")
    empty = PacketTiming()
    if any(timing != empty for timing in work.timings[number:]):
        raise ValueError("unexpected future packet activity")

    keys = set()
    last_ns = tick = deferred = 0
    for packet, timing, row in zip(
        packets[:number], work.timings[:number], work.applied, strict=True
    ):
        tick, last_ns = _poll(packet, timing, last_ns, origin_ns)
        deferred += int(tick == packet.deferred_tick)
        keys.add(_check_receipt(packet, tick, row))
    _totals(work, number, deferred)
    return tick, frozenset(keys)
