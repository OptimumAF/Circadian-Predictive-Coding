"""Opt-in causal release times for a future writer on the long feedback schedule."""

from collections.abc import Callable

from scripts.long_feedback_schedule import SCHEDULE


def _stamp(value: int, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError("expected an integer nanosecond stamp at or after its lower bound")
    return value


class PacketRelease:
    """One owner, one scheduled packet, one absolute monotonic clock.

    The caller supplies trusted phase returns and a cancellation-aware wait
    that returns its actual wake stamp. This helper never polls the learner.
    """

    def __init__(
        self,
        number: int,
        *,
        origin_ns: int,
        deadline_ns: int,
        wait_until: Callable[[int], int],
    ) -> None:
        if type(number) is not int or not 1 <= number <= len(SCHEDULE.packets):
            raise ValueError("expected a scheduled packet number")
        self._packet = SCHEDULE.packets[number - 1]
        self._origin = _stamp(origin_ns, 0)
        self._deadline = _stamp(deadline_ns, self._origin + 1)
        self._wait_until = wait_until
        self._pending = True
        self._label_start: int | None = None

    def _release(self, prior_tick: int, tick: int, returned_ns: int) -> int:
        prior_due = self._origin + SCHEDULE.writer_ns(prior_tick)
        due = self._origin + SCHEDULE.writer_ns(tick)
        delay = due - prior_due
        target = max(due, _stamp(returned_ns, prior_due) + delay)
        if target >= self._deadline:
            raise TimeoutError("release cannot fit before the deadline")
        actual = _stamp(self._wait_until(target), target)
        if actual >= self._deadline:
            raise TimeoutError("release woke at or after the deadline")
        return actual

    def label(self, observation_return_ns: int) -> int:
        """Wait until the full nominal delay has elapsed since observation return."""
        if not self._pending:
            self._label_start = None
            raise ValueError("label opportunity already consumed")
        # Spend the opportunity before any external call. A failed wait is terminal.
        self._pending = False
        packet = self._packet
        self._label_start = self._release(
            packet.observation_tick, packet.label_tick, observation_return_ns
        )
        return self._label_start

    def after_first_poll(self, poll_return_ns: int, reason: str | None) -> int | None:
        """Return the only allowed later wake, or None on a successful first poll."""
        start = self._label_start
        self._pending = False
        self._label_start = None
        if start is None:
            raise ValueError("expected one released label and its first poll")
        _stamp(poll_return_ns, start)
        if poll_return_ns >= self._deadline:
            raise TimeoutError("first poll reached the deadline")
        packet = self._packet
        later = packet.later_opportunity(packet.label_tick, reason)
        if later is None:
            return None
        return self._release(packet.label_tick, later, poll_return_ns)
