"""Evaluate detached snapshots only at a live guarded cycle's committed boundaries."""

from collections.abc import Callable
from threading import Lock
from typing import Any

from scripts.feedback_completion import checked_completion
from scripts.feedback_guard_prefix import checked_prefix
from scripts.feedback_guard_probes import GuardProbes
from scripts.feedback_packet_cycle import GuardedCycle
from scripts.feedback_packet_writer import _CANDIDATE, _SOURCE
from scripts.feedback_train_blocks import Matrix
from scripts.long_feedback_schedule import SCHEDULE
from scripts.scheduled_feedback_window import _guard
from src.adapters.native_wake_publication import POLICY
from src.adapters.promotion_rejection_demo import _digest
from src.core.actor_ports import CandidateState, VersionedState
from src.core.experience import AppliedExperience
from src.core.learner_ports import NativeLearner
from src.core.promotion_guard import PromotionGuardReport

_DUE = tuple(packet.number for packet in SCHEDULE.packets if packet.guard_due)


def _actor_digest(actor: VersionedState[Any]) -> str:
    if (
        type(actor) is not VersionedState
        or type(actor.actor_version) is not str
        or actor.actor_version != _SOURCE
    ):
        raise ValueError("expected the original pilot actor")
    return _digest(actor.state)


def _candidate_digest(candidate: CandidateState[Any], number: int) -> str:
    if (
        type(candidate) is not CandidateState
        or type(candidate.actor_version) is not str
        or candidate.actor_version != _SOURCE
        or type(candidate.learner_version) is not str
        or candidate.learner_version != _CANDIDATE
    ):
        raise ValueError("candidate model version differs")
    revision = (
        candidate.wake_updates,
        candidate.consolidation_attempts,
        candidate.consolidations_completed,
    )
    if any(type(value) is not int for value in revision) or revision != (number, 0, 0):
        raise ValueError("candidate revision differs from the committed prefix")
    return _digest(candidate.state)


class FeedbackAssessment:
    """One serial sequence. Only trusted in-memory snapshots may reach these ports.

    A report records a completed evaluation. The owning cycle separately checks
    its return time and is the only source of a final recommendation.
    """

    def __init__(
        self,
        *,
        cycle: Callable[[], GuardedCycle],
        actor: VersionedState[Any],
        candidate: Callable[[int], CandidateState[Any]],
        build: Callable[[Any], NativeLearner[Matrix, Matrix, Matrix, Any]],
        state_valid: Callable[[Any], bool],
        clock: Callable[[], float],
    ) -> None:
        if not callable(cycle) or not callable(candidate):
            raise ValueError("assessment requires callable cycle and candidate ports")
        self._actor = actor
        self._original = _actor_digest(actor)
        self._cycle = cycle
        self._owner: GuardedCycle | None = None
        self._candidate = candidate
        self._probes = GuardProbes(build=build, state_valid=state_valid, clock=clock)
        self._reports: tuple[PromotionGuardReport, ...] = ()
        self._lock = Lock()
        self._active = self._failed = False

    @property
    def reports(self) -> tuple[PromotionGuardReport, ...]:
        return self._reports

    @property
    def attempted(self) -> int:
        return self._probes.attempted

    @property
    def returned(self) -> int:
        return self._probes.returned

    def require_completion(
        self, cycle: GuardedCycle, receipts: tuple[AppliedExperience, ...]
    ) -> bool:
        """Check the original return against settled evidence without calling any ports."""
        with self._lock:
            if self._active or self._failed:
                raise RuntimeError("assessment active or failed")
            owner = self._owner
            if owner is None or cycle is not owner or len(self._reports) != len(_DUE):
                raise ValueError("expected the original completed assessment cycle")
            # A wrapper can change the last verdict after the final report.
            # Check the actual writer return as well as all recorded verdicts.
            if owner.returned(receipts) is not True:
                raise ValueError("expected the original cycle return")
            owner._check_owner()
            work = owner.work
            # The inbox returns a new tuple view. Its entries must still be
            # the exact updates returned by this run, in their original order.
            if len(receipts) != len(work.applied) or any(
                old is not live for old, live in zip(receipts, work.applied, strict=True)
            ):
                raise ValueError("committed updates changed after the writer returned")
            return checked_completion(
                work=work,
                guards=owner.guards,
                reports=self.reports,
                origin_ns=owner._origin,
                deadline_ns=owner._clock._deadline,
                actor_digest=self._original,
                attempted=self.attempted,
                returned=self.returned,
            )

    def __call__(self, number: int) -> bool:
        with self._lock:
            index = len(self._reports)
            if self._failed or self._active or index == len(_DUE):
                self._failed = True
                raise RuntimeError("assessment stopped, active or exhausted")
            self._active = True
        try:
            if type(number) is not int or number != _DUE[index]:
                raise ValueError("expected the next scheduled assessment")
            report = self._assess(number, index)
            with self._lock:
                if self._failed:
                    raise RuntimeError("assessment reentered")
                self._reports += (report,)
                self._active = False
            return report.decision.accepted
        except BaseException:
            with self._lock:
                self._failed = True
                self._active = False
            raise

    def _assess(self, number: int, index: int) -> PromotionGuardReport:
        owner = self._cycle()
        if type(owner) is not GuardedCycle or (
            self._owner is not None and owner is not self._owner
        ):
            raise ValueError("expected the original guarded cycle")
        self._owner = owner
        # A callback that raised before returning also has one outstanding attempt.
        # Counters alone cannot distinguish it from the currently executing guard.
        if not owner.assessing(number):
            raise RuntimeError("assessment requires a live guard")
        guards = owner.guards
        if (
            guards.attempted != index + 1
            or guards.returned != index
            or len(guards.checked_ns) != index
            or guards.verdicts != tuple(r.decision.accepted for r in self._reports)
            or guards.recommendation is not None
        ):
            raise ValueError("assessment outside its current guard")
        tick, training_ids = checked_prefix(number, owner.work, origin_ns=owner._origin)
        if _actor_digest(self._actor) != self._original:
            raise ValueError("original actor changed")
        candidate = self._candidate(number)
        pin = _candidate_digest(candidate, number)
        if _actor_digest(self._actor) != self._original:
            raise ValueError("actor changed while obtaining candidate")
        owner._check_owner()
        if self._failed or not owner.assessing(number):
            raise RuntimeError("assessment stopped or reentered")
        report = self._probes.evaluator.evaluate(
            POLICY,
            self._actor,
            candidate,
            _guard("new", tick),
            _guard("old", tick),
            now=tick,
            training_ids=training_ids,
        )
        # Invalid state can yield a refusal with no model calls. It is not a
        # measured decision and cannot consume a slot as a completed report.
        expected = 4 * (index + 1)
        if self.attempted != expected or self.returned != expected:
            raise ValueError("expected four completed assessment predictions")
        if (
            report.actor_snapshot_digest != self._original
            or report.candidate_snapshot_digest != pin
            or _actor_digest(self._actor) != self._original
            or _candidate_digest(candidate, number) != pin
        ):
            raise ValueError("assessment snapshot changed")
        return report
