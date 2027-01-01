"""Manual guarded prefixes with detached, scripted two-row readouts."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from guarded_cycle_fixtures import make_guarded

from scripts import feedback_guard_prefix
from scripts.feedback_assessment import FeedbackAssessment
from scripts.feedback_train_blocks import Matrix
from src.core.actor_ports import CandidateState, VersionedState
from src.core.experience import Experience
from src.core.learner_ports import TrainingDiagnostic

_State = dict[str, int]


class _Readout:
    def __init__(self, state: _State, predict: Callable[[int, Matrix], Matrix]) -> None:
        self.restore_state(state)
        self._predict = predict

    def restore_state(self, snapshot: _State) -> None:
        self._state = snapshot.copy()

    def snapshot_state(self) -> _State:
        return self._state.copy()

    def predict(self, features: Matrix) -> Matrix:
        return self._predict(self._state["step"], features)

    def train_batch(self, features: Matrix, targets: Matrix) -> TrainingDiagnostic:
        raise AssertionError("guard readouts must never train")


def _candidate(number: int) -> CandidateState[_State]:
    return CandidateState("pilot-base", "pilot-new", {"step": number}, number, 0, 0)


class AssessedScenario:
    """Resolve user ports late so individual controls can replace just one callback."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> None:
        self.lane = make_guarded(monkeypatch)
        # Match the fixture's two repeats. Production accepts the full geometry only.
        monkeypatch.setattr(feedback_guard_prefix, "FULL_ROWS", 8)
        self.actor: VersionedState[_State] = overrides.pop(
            "actor", VersionedState("pilot-base", {"step": 0})
        )
        self.candidate: Callable[[int], CandidateState[_State]] = _candidate
        self.predict: Callable[[int, Matrix], Matrix] = lambda step, x: np.array(
            [[0.0], [1.0]], dtype=np.float64
        )
        self.clock: Callable[[], float] = lambda: self.lane.now / 1e9
        self.build: Callable[[_State], _Readout] = lambda state: _Readout(
            state, lambda step, x: self.predict(step, x)
        )
        self.state_valid: Callable[[_State], bool] = lambda state: type(state.get("step")) is int
        ports: dict[str, Any] = {
            "cycle": lambda: self.lane.cycle,
            "actor": self.actor,
            "candidate": lambda number: self.candidate(number),
            "build": lambda state: self.build(state),
            "state_valid": lambda state: self.state_valid(state),
            "clock": lambda: self.clock(),
        }
        ports.update(overrides)
        self.assessment = FeedbackAssessment(**ports)
        self.lane.guard = self.assessment

    def run_prefix(self, number: int) -> None:
        """Stop after the requested prefix without consuming another observation."""
        if type(number) is not int or not 1 <= number <= 16:
            raise ValueError("expected one to sixteen scripted packets")

        class PrefixComplete(Exception):
            pass

        observe = self.lane.observe

        def bounded(index: int) -> Experience[Matrix]:
            if index == number + 1:
                raise PrefixComplete
            return observe(index)

        try:
            self.lane.cycle.run(bounded, self.lane.arrive)
        except PrefixComplete:
            return
        raise AssertionError("scripted prefix boundary was skipped")


def make_assessed(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> AssessedScenario:
    return AssessedScenario(monkeypatch, **overrides)
