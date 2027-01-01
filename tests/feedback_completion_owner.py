"""Completion belongs to the settled writer and its actual return, never a prefix."""

from dataclasses import replace

import pytest
from feedback_assessment_fixtures import make_assessed
from guarded_cycle_fixtures import GuardedScenario


def test_original_return_allows_repeated_checks(completed):
    cycle, assessment = completed.cycle, completed.assessment
    reports, guards = assessment.reports, cycle.guards
    assert cycle.returned(completed.receipts) is True
    assert assessment.require_completion(cycle, completed.receipts) is True
    assert assessment.require_completion(cycle, completed.receipts) is True
    assert assessment.reports == reports and cycle.guards == guards
    assert assessment.attempted == assessment.returned == 256


def test_equal_receipts_cannot_replace_the_return(completed):
    cycle, original = completed.cycle, completed.receipts
    copied = tuple(list(original))
    assert copied == original and copied is not original
    assert cycle.returned(copied) is False
    with pytest.raises(ValueError):
        completed.assessment.require_completion(cycle, copied)
    assert cycle.returned(original) is True


def test_foreign_cycle_cannot_borrow_the_return(completed):
    foreign = GuardedScenario().cycle
    assert foreign.returned(completed.receipts) is False
    with pytest.raises(ValueError):
        completed.assessment.require_completion(foreign, completed.receipts)
    assert not foreign.work.terminal
    assert completed.assessment.require_completion(completed.cycle, completed.receipts) is True


def test_unstarted_cycle_has_no_return(monkeypatch):
    scene = make_assessed(monkeypatch)
    cycle = scene.lane.cycle
    assert cycle.returned(None) is False
    assert cycle.returned(()) is False
    with pytest.raises(ValueError):
        scene.assessment.require_completion(cycle, ())
    assert not cycle.work.terminal and not scene.assessment.reports


def test_active_and_interrupted_prefix_has_no_completion(monkeypatch):
    scene = make_assessed(monkeypatch)
    cycle, assessment = scene.lane.cycle, scene.assessment
    predict = scene.predict
    active_queries: list[int] = []

    def query_inside_prediction(step, features):
        if assessment.attempted == 4:
            active_queries.append(step)
            assert cycle.returned(cycle.work.applied) is False
            with pytest.raises(RuntimeError):
                assessment.require_completion(cycle, cycle.work.applied)
        return predict(step, features)

    scene.predict = query_inside_prediction
    scene.run_prefix(8)
    assert active_queries == [8]
    assert cycle.work.terminal and len(cycle.work.applied) == 8
    assert cycle.guards.verdicts == (True,) and len(cycle.guards.checked_ns) == 1
    assert cycle.returned(cycle.work.applied) is False
    with pytest.raises(ValueError):
        assessment.require_completion(cycle, cycle.work.applied)
    assert len(assessment.reports) == 1 and assessment.attempted == assessment.returned == 4


def test_guard_failure_after_assessment_has_no_return(monkeypatch):
    scene = make_assessed(monkeypatch)
    cycle, assessment = scene.lane.cycle, scene.assessment

    def lose_verdict(number):
        assert assessment(number) is True
        raise LookupError("invented loss after assessment")

    scene.lane.guard = lose_verdict
    with pytest.raises(LookupError, match="invented loss"):
        scene.run_prefix(8)

    assert cycle.returned(cycle.work.applied) is False
    assert cycle.guards.attempted == 1 and cycle.guards.returned == 0
    with pytest.raises(ValueError):
        assessment.require_completion(cycle, cycle.work.applied)
    assert len(assessment.reports) == 1 and assessment.attempted == assessment.returned == 4


def test_swallowed_assessment_reentry_stops_completion(monkeypatch):
    scene = make_assessed(monkeypatch)
    cycle, assessment = scene.lane.cycle, scene.assessment
    candidate = scene.candidate

    def nested(number):
        with pytest.raises(RuntimeError):
            assessment(number)
        return candidate(number)

    scene.candidate = nested
    with pytest.raises(RuntimeError):
        scene.run_prefix(8)
    assert cycle.work.completed == 8 and cycle.returned(cycle.work.applied) is False
    with pytest.raises(RuntimeError):
        assessment.require_completion(cycle, cycle.work.applied)
    assert assessment.reports == () and assessment.attempted == assessment.returned == 0


def test_nested_writer_attempt_cannot_settle_a_prefix(monkeypatch):
    scene = make_assessed(monkeypatch)
    lane, assessment = scene.lane, scene.assessment

    def nested(number):
        verdict = assessment(number)
        with pytest.raises(RuntimeError):
            lane.run()
        return verdict

    lane.guard = nested
    scene.run_prefix(8)
    cycle = lane.cycle
    assert cycle.work.completed == 8 and cycle.guards.verdicts == (True,)
    assert cycle.returned(cycle.work.applied) is False
    with pytest.raises(ValueError):
        assessment.require_completion(cycle, cycle.work.applied)
    assert len(assessment.reports) == 1 and assessment.attempted == assessment.returned == 4


def test_changed_live_receipt_invalidates_the_original_return(completed, monkeypatch):
    cycle = completed.cycle
    work = cycle.work
    applied = (replace(work.applied[0]), *work.applied[1:])
    assert applied == completed.receipts and applied[0] is not completed.receipts[0]
    monkeypatch.setattr(type(cycle), "work", property(lambda _: replace(work, applied=applied)))
    with pytest.raises(ValueError, match="committed updates"):
        completed.assessment.require_completion(cycle, completed.receipts)
