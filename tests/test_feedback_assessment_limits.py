"""Separate measured policy boundaries from the writer's physical return check."""

import numpy as np
import pytest
from feedback_assessment_fixtures import make_assessed
from guarded_cycle_fixtures import ORIGIN

_MS = 1_000_000


@pytest.mark.parametrize(
    "positive, delay_ns, reasons",
    [
        (1.0, 60 * _MS, ()),
        (1.0, 60 * _MS + 1, ("latency",)),
        (0.5, 0, ("new_task_utility",)),
    ],
)
def test_policy_limits_issue_checked_verdicts(monkeypatch, positive, delay_ns, reasons):
    scene = make_assessed(monkeypatch)
    lane = scene.lane
    # Rebase the observation clock at packet eight so 60 ms starts at zero,
    # avoiding cancellation error in a difference of two floating-point seconds.
    eighth_label = ORIGIN + (80 + 7 * 600 + 100) * _MS
    scene.clock = lambda: (lane.now - eighth_label) / 1_000_000_000
    calls: list[int] = []

    def scripted(step, features):
        calls.append(step)
        if len(calls) == 2:
            lane.now += delay_ns
        # One missed negative puts both snapshots exactly at the utility
        # floor. A weaker positive lowers both without introducing any drop.
        return np.array([[1.0], [positive]], dtype=np.float64)

    scene.predict = scripted
    scene.run_prefix(8)

    meter = lane.cycle.guards
    (report,) = scene.assessment.reports
    assert calls == [0, 8, 0, 8]
    assert scene.assessment.attempted == scene.assessment.returned == 4
    expected = 0.5 if positive == 1.0 else 0.375
    assert report.evidence.utilities == (expected,) * 4
    assert report.evidence.candidate_max_prediction_seconds == delay_ns / 1_000_000_000
    assert report.decision.reasons == reasons
    assert report.decision.accepted is (not reasons)
    assert meter.verdicts == (not reasons,)
    assert meter.checked_ns == (eighth_label + delay_ns,)
    assert meter.recommendation is None


@pytest.mark.parametrize("stop", ["deadline", "cancelled"])
def test_completed_assessment_survives_unchecked_guard_return(monkeypatch, stop):
    scene = make_assessed(monkeypatch)
    lane = scene.lane
    predict = scene.predict
    # The policy clock is stationary. Only the outer check observes expiry.
    scene.clock = lambda: 0.0
    calls = 0

    def expire(step, features):
        nonlocal calls
        result = predict(step, features)
        calls += 1
        if calls == 4:
            if stop == "deadline":
                lane.now = ORIGIN + 311_000_000_000
            else:
                lane.cancelled = lambda: True
        return result

    scene.predict = expire
    error = TimeoutError if stop == "deadline" else RuntimeError
    with pytest.raises(error, match=stop):
        scene.run_prefix(8)

    (report,) = scene.assessment.reports
    assert report.decision.accepted and report.evidence.candidate_max_prediction_seconds == 0.0
    assert calls == scene.assessment.attempted == scene.assessment.returned == 4
    assert lane.cycle.work.completed == lane.budget.updates_completed == 8
    meter = lane.cycle.guards
    assert meter.attempted == meter.returned == 1
    assert meter.verdicts == (True,)
    assert meter.checked_ns == () and meter.recommendation is None
