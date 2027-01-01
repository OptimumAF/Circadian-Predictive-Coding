"""Reconcile settled, trusted feedback records without invoking any owner ports."""

from scripts.feedback_guard_meter import GuardWork
from scripts.feedback_guard_prefix import checked_prefix
from scripts.feedback_packet_cycle import CycleWork
from scripts.feedback_report_check import require_report
from scripts.long_feedback_schedule import SCHEDULE
from src.core.experience import require_tick
from src.core.promotion_guard import PromotionGuardReport

_DUE = tuple(packet.number for packet in SCHEDULE.packets if packet.guard_due)
_CALLS = SCHEDULE.costs.guard_calls


def _require_totals(
    guards: GuardWork, reports: tuple[PromotionGuardReport, ...], attempted: int, returned: int
) -> None:
    if type(guards) is not GuardWork:
        raise ValueError("expected a guarded writer ledger")
    for count, expected in (
        (attempted, _CALLS),
        (returned, _CALLS),
        (guards.attempted, len(_DUE)),
        (guards.returned, len(_DUE)),
    ):
        if type(count) is not int or count != expected:
            raise ValueError("incomplete assessment or guard calls")
    for rows in (guards.verdicts, guards.checked_ns, reports):
        if type(rows) is not tuple or len(rows) != len(_DUE):
            raise ValueError("expected one verdict, checked stamp and report per guard")


def _require_stamp(number: int, stamp: int, work: CycleWork, deadline_ns: int) -> None:
    # checked_prefix has already verified which poll committed and all writer
    # boundaries. Equal stamps on either side are valid on a coarse clock.
    timing = work.timings[number - 1]
    poll = timing.second_poll_return_ns
    if poll is None:
        poll = timing.first_poll_return_ns
    if type(stamp) is not int or poll is None or not poll <= stamp < deadline_ns:
        raise ValueError("guard check outside the committed poll and deadline")
    if number < len(work.timings):
        wake = work.timings[number].observation_wake_ns
        if wake is None or stamp > wake:
            raise ValueError("guard check after the following observation wake")


def checked_completion(
    *,
    work: CycleWork,
    guards: GuardWork,
    reports: tuple[PromotionGuardReport, ...],
    origin_ns: int,
    deadline_ns: int,
    actor_digest: str,
    attempted: int,
    returned: int,
) -> bool:
    """Return the final checked decision, including a measured refusal."""
    require_tick(origin_ns, "writer origin")
    require_tick(deadline_ns, "writer deadline")
    if not origin_ns < deadline_ns <= origin_ns + SCHEDULE.publish_by_ns:
        raise ValueError("expected the guarded writer clock interval")
    _require_totals(guards, reports, attempted, returned)
    checked_prefix(len(SCHEDULE.packets), work, origin_ns=origin_ns)
    for number, stamp, verdict, report in zip(
        _DUE, guards.checked_ns, guards.verdicts, reports, strict=True
    ):
        _require_stamp(number, stamp, work, deadline_ns)
        require_report(report, number=number, work=work, actor_digest=actor_digest)
        if type(verdict) is not bool or verdict is not report.decision.accepted:
            raise ValueError("checked guard verdict differs from the assessment")
    if guards.recommendation is not guards.verdicts[-1]:
        raise ValueError("final recommendation differs from the last checked guard")
    return guards.verdicts[-1]
