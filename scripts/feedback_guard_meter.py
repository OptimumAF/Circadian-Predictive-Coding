"""One serial guard ledger for the declared delayed feedback schedule."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import Lock, get_ident

from scripts.long_feedback_schedule import SCHEDULE
from src.core.experience import require_tick

_DUE = tuple(packet.number for packet in SCHEDULE.packets if packet.guard_due)


@dataclass(frozen=True, slots=True)
class GuardWork:
    """A valid verdict can survive a failed deadline check without a checked stamp."""

    attempted: int = 0
    returned: int = 0
    verdicts: tuple[bool, ...] = ()
    checked_ns: tuple[int, ...] = ()
    recommendation: bool | None = None


class GuardMeter:
    """Spend each guard once. Only the final checked verdict can recommend publication."""

    def __init__(self, guard: Callable[[int], bool], check: Callable[[], int]) -> None:
        if not callable(guard) or not callable(check):
            raise ValueError("expected callable guard and clock check")
        self._guard, self._check = guard, check
        self._entry = Lock()
        self._active = self._failed = False
        self._work = GuardWork()
        self._callback: tuple[int, int] | None = None

    @property
    def work(self) -> GuardWork:
        with self._entry:
            return replace(self._work)

    def assessing(self, number: object) -> bool:
        """Attempts alone cannot distinguish an active callback from one that raised."""
        if type(number) is not int:
            return False
        with self._entry:
            return not self._failed and self._callback == (number, get_ident())

    def evaluate(self, number: int) -> None:
        """Charge before calling out. Neither callback may reopen a spent slot."""
        with self._entry:
            prior = self._work
            index = prior.attempted
            if self._failed or self._active or index == len(_DUE):
                self._failed = True
                raise RuntimeError("guard meter stopped, active or exhausted")
            if type(number) is not int or number != _DUE[index]:
                self._failed = True
                raise ValueError("expected the next scheduled guard packet")
            self._active = True
            self._work = replace(prior, attempted=index + 1)
            self._callback = (number, get_ident())

        # Leave the lock free across both ports. Even a swallowed reentry
        # invalidates the outer call without erasing work already returned.
        try:
            try:
                verdict = self._guard(number)
            finally:
                with self._entry:
                    self._callback = None
            self._work = replace(self._work, returned=prior.returned + 1)
            if type(verdict) is not bool:
                raise ValueError("expected an exact boolean guard verdict")
            self._work = replace(self._work, verdicts=prior.verdicts + (verdict,))
            if self._failed:
                raise RuntimeError("guard callback reentered the meter")

            stamp = self._check()
            require_tick(stamp, "guard return stamp")
            if prior.checked_ns and stamp < prior.checked_ns[-1]:
                raise ValueError("guard clock moved backwards")
            with self._entry:
                self._work = replace(self._work, checked_ns=prior.checked_ns + (stamp,))
                if self._failed:
                    raise RuntimeError("guard clock reentered the meter")
                if number == _DUE[-1]:
                    self._work = replace(self._work, recommendation=verdict)
                self._active = False
        except BaseException:
            with self._entry:
                self._failed = True
                self._active = False
            raise
