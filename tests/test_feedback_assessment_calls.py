"""A failed detached read leaves its exact charge and no completed guard decision."""

import numpy as np
import pytest

from feedback_assessment_fixtures import make_assessed


@pytest.mark.parametrize(
    "position, fault",
    [
        (1, "raise"),
        (2, "raise"),
        (4, "raise"),
        (1, "list"),
        (2, "vector"),
        (3, "float32"),
        (4, "nonfinite"),
        (3, "negative"),
        (4, "above_one"),
    ],
)
def test_partial_predictions_are_debited_before_dispatch_and_before_validation(
    monkeypatch, position, fault
):
    scenario = make_assessed(monkeypatch)
    assessment = scenario.assessment
    calls: list[int] = []
    normal = scenario.predict

    def interrupt(step, features):
        calls.append(step)
        assert features.shape == (2, 2)
        assert assessment.attempted == len(calls)
        assert assessment.returned == len(calls) - 1
        if len(calls) < position:
            return normal(step, features)
        if fault == "raise":
            raise LookupError("scripted detached prediction failed")
        if fault == "list":
            return [[0.0], [1.0]]
        if fault == "vector":
            return np.array([0.0, 1.0])
        if fault == "float32":
            return np.array([[0.0], [1.0]], dtype=np.float32)
        if fault == "nonfinite":
            return np.array([[0.0], [np.nan]])
        if fault == "negative":
            return np.array([[-0.01], [1.0]])
        return np.array([[0.0], [1.01]])

    monkeypatch.setattr(scenario, "predict", interrupt)
    with pytest.raises(LookupError if fault == "raise" else ValueError):
        scenario.run_prefix(8)

    returned = position - int(fault == "raise")
    assert calls == [0, 8, 0, 8][:position]
    assert (assessment.attempted, assessment.returned) == (position, returned)
    assert assessment.reports == ()
    guards = scenario.lane.cycle.guards
    assert guards.attempted == 1 and guards.returned == 0
    assert guards.verdicts == guards.checked_ns == ()
    assert guards.recommendation is None
    assert scenario.lane.cycle.work.completed == 8

    with pytest.raises(RuntimeError):
        assessment(8)
    assert (assessment.attempted, assessment.returned) == (position, returned)
    assert len(calls) == position and assessment.reports == ()


def test_one_learner_returned_for_both_roles_fails_before_any_prediction(monkeypatch):
    scenario = make_assessed(monkeypatch)
    shared = scenario.build(scenario.actor.state)
    builds: list[int] = []

    def reuse(state):
        builds.append(state["step"])
        return shared

    monkeypatch.setattr(scenario, "build", reuse)
    monkeypatch.setattr(
        scenario, "predict", lambda *_: pytest.fail("shared model reached prediction")
    )
    with pytest.raises(ValueError):
        scenario.run_prefix(8)
    assert builds == [0, 8]
    assert scenario.assessment.attempted == scenario.assessment.returned == 0
    assert scenario.assessment.reports == ()
    assert scenario.lane.cycle.guards.attempted == 1
    assert scenario.lane.cycle.guards.returned == 0
