"""Two completed manual-clock cycles with the same final writer verdict."""

import numpy as np
import pytest
from feedback_assessment_fixtures import make_assessed

from scripts.feedback_train_blocks import RestorationWork
from src.core.promotion_guard import PromotionDecision


def _settled(scenario, receipts, expected_decision):
    lane, assessment = scenario.lane, scenario.assessment
    cycle = lane.cycle
    work, guards = cycle.work, cycle.guards
    assert cycle.returned(receipts) is True
    assert len(receipts) == 512 and receipts == work.applied
    assert work.terminal and work.decisions == 1024 and work.deferrals == 0
    assert work.admitted == work.completed == lane.budget.updates_completed == 512
    assert work.sink_attempted == work.sink_returned == 512
    assert work.restoration == RestorationWork(512, 4096, 98_304, 512, 512)
    assert guards.attempted == guards.returned == len(guards.checked_ns) == 64
    assert guards.checked_ns[-1] == lane.now
    assert guards.verdicts == (True,) * 63 + (False,)
    assert guards.recommendation is False
    assert assessment.attempted == assessment.returned == 256
    reports = assessment.reports
    assert len(reports) == 64
    assert all(report.decision.accepted is True for report in reports[:-1])
    assert reports[-1].candidate_revision == (512, 0, 0)
    assert reports[-1].decision == expected_decision
    return work, guards, reports


def test_changed_last_return_is_detected_after_the_writer_settles(monkeypatch):
    scenario = make_assessed(monkeypatch)
    lane, assessment = scenario.lane, scenario.assessment

    def invert_last(number):
        accepted = assessment(number)
        return not accepted if number == 512 else accepted

    lane.guard = invert_last
    receipts = lane.run()
    accepted = PromotionDecision(True, ())
    before = _settled(scenario, receipts, accepted)
    assert before[2][-1].evidence.utilities == (1.0, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        assessment.require_completion(lane.cycle, receipts)
    assert _settled(scenario, receipts, accepted) == before


def test_checked_last_old_task_refusal_is_a_completed_false_decision(monkeypatch):
    scenario = make_assessed(monkeypatch)
    lane, assessment = scenario.lane, scenario.assessment
    predict = scenario.predict

    def forget_last_old_pair(step, x):
        if step == 512 and x[0, 0] != 0:
            return np.array([[1.0], [0.0]], dtype=np.float64)
        return predict(step, x)

    scenario.predict = forget_last_old_pair
    receipts = lane.run()
    refused = PromotionDecision(False, ("old_task_retention",))
    before = _settled(scenario, receipts, refused)
    assert before[2][-1].evidence.utilities == (1.0, 1.0, 1.0, 0.0)
    assert assessment.require_completion(lane.cycle, receipts) is False
    assert _settled(scenario, receipts, refused) == before
