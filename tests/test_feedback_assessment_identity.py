"""Reject a mismatched detached assessment without losing committed writer work."""

from dataclasses import replace

from feedback_assessment_fixtures import make_assessed
import pytest


def _expect_identity_stop(scenario, number):
    assessment = scenario.assessment
    cycle = scenario.lane.cycle
    with pytest.raises(ValueError):
        scenario.run_prefix(number)

    work = cycle.work
    assert work.terminal and work.completed == scenario.lane.budget.updates_completed == number
    assert work.admitted == work.sink_attempted == work.sink_returned == number
    assert tuple(receipt.update_number for receipt in work.applied) == tuple(range(1, number + 1))
    assert work.timings[number - 1].first_poll_return_ns is not None
    assert work.timings[number].observation_wake_ns is None

    # Only earlier fully checked assessments may survive this boundary.
    prior = number // 8 - 1
    reports = assessment.reports
    assert tuple(report.candidate_revision for report in reports) == ((8, 0, 0),) * prior
    assert assessment.attempted == assessment.returned == 4 * prior
    guards = cycle.guards
    assert guards.attempted == prior + 1
    assert guards.returned == len(guards.checked_ns) == prior
    assert guards.verdicts == (True,) * prior
    assert guards.recommendation is None

    with pytest.raises(RuntimeError):
        assessment(number)
    assert assessment.reports == reports
    assert assessment.attempted == assessment.returned == 4 * prior
    assert cycle.guards == guards and cycle.work == work


@pytest.mark.parametrize(
    "change",
    [
        {"actor_version": "other-base"},
        {"learner_version": "other-candidate"},
        {"wake_updates": 7},
        {"wake_updates": 9},
        {"consolidation_attempts": 1},
        {"consolidations_completed": 1},
        {"consolidation_attempts": False},
    ],
)
def test_candidate_must_match_the_eighth_paid_update(monkeypatch, change):
    scenario = make_assessed(monkeypatch)
    candidate = scenario.candidate
    scenario.candidate = lambda number: replace(candidate(number), **change)
    _expect_identity_stop(scenario, 8)


def test_actor_digest_is_pinned_before_first_assessment(monkeypatch):
    scenario = make_assessed(monkeypatch)
    scenario.actor.state["step"] = 1
    _expect_identity_stop(scenario, 8)


def test_second_candidate_callback_cannot_replace_the_checked_source(monkeypatch):
    scenario = make_assessed(monkeypatch)
    candidate = scenario.candidate
    calls = []

    def drifting(number):
        calls.append(number)
        snapshot = candidate(number)
        if number == 16:
            scenario.actor.state["step"] = 1
        return snapshot

    scenario.candidate = drifting
    _expect_identity_stop(scenario, 16)
    assert calls == [8, 16]


def test_invalid_candidate_state_halts_before_readouts(monkeypatch):
    scenario = make_assessed(monkeypatch, state_valid=lambda state: state["step"] == 0)
    _expect_identity_stop(scenario, 8)
