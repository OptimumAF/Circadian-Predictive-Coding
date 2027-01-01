"""Ten eight-packet prefixes on the tiny scripted lane, with no model evaluation."""

from contextlib import ExitStack
from dataclasses import replace

import pytest
from feedback_assessment_fixtures import make_assessed

from scripts.feedback_guard_prefix import checked_prefix
from scripts.feedback_packet_cycle import CycleWork


class PrefixCaptured(Exception):
    """Stop inside the first guard, before any observation of the next packet."""


@pytest.fixture
def prefix(monkeypatch) -> CycleWork:
    lane = make_assessed(monkeypatch).lane
    observe, arrive, wait = lane.observe, lane.arrive, lane.wait
    captured: list[CycleWork] = []

    with ExitStack() as reader:

        def delayed_observation(number):
            assert 1 <= number <= 8
            row = observe(number)
            if number == 8:
                lane.now += 13
            return row

        def delayed_label(number):
            event = arrive(number)
            if number == 8:
                reader.enter_context(lane.gate.serving())
                lane.now += 17
            return event

        def wake(target):
            if lane.gate.snapshot().active_serving_requests:
                reader.close()
            return wait(target)

        def capture(number):
            assert number == 8
            captured.append(lane.cycle.work)
            raise PrefixCaptured

        lane.observe, lane.arrive, lane.wait = delayed_observation, delayed_label, wake
        lane.guard = capture
        with pytest.raises(PrefixCaptured):
            lane.run()

    (work,) = captured
    assert work.terminal and work.decisions == 17 and work.deferrals == 1
    assert work.completed == len(work.applied) == 8
    assert work.timings[7].first_deferred_reason == "serving_active"
    return work


def test_deferred_guard_sees_the_eighth_commit_and_every_training_identity(prefix):
    tick, keys = checked_prefix(8, prefix)
    assert type(tick) is int and tick == 176
    assert type(keys) is frozenset
    assert keys == frozenset(("pilot", f"packet-{number}") for number in range(1, 9))


def test_consecutive_commits_cannot_reuse_a_label_event(prefix):
    last = replace(prefix.applied[7], event_id=prefix.applied[6].event_id)
    with pytest.raises(ValueError):
        checked_prefix(8, replace(prefix, applied=(*prefix.applied[:7], last)))


def test_an_earlier_candidate_version_cannot_drift_before_the_guard(prefix):
    prior = replace(prefix.applied[0], learner_version="other")
    with pytest.raises(ValueError):
        checked_prefix(8, replace(prefix, applied=(prior, *prefix.applied[1:])))


def test_true_is_not_the_first_update_number(prefix):
    prior = replace(prefix.applied[0], update_number=True)
    with pytest.raises(ValueError):
        checked_prefix(8, replace(prefix, applied=(prior, *prefix.applied[1:])))


def test_service_denial_cannot_be_applied_at_the_original_label_tick(prefix):
    last = replace(prefix.applied[7], applied_at=prefix.applied[7].arrived_at)
    with pytest.raises(ValueError):
        checked_prefix(8, replace(prefix, applied=(*prefix.applied[:7], last)))


def test_returned_updates_cannot_hide_a_missing_restoration_charge(prefix):
    unpaid = replace(prefix.restoration, charged=7)
    with pytest.raises(ValueError):
        checked_prefix(8, replace(prefix, restoration=unpaid))


def test_deferred_wake_requires_its_original_denial(prefix):
    altered = replace(prefix.timings[7], first_deferred_reason=None)
    timings = (*prefix.timings[:7], altered, *prefix.timings[8:])
    with pytest.raises(ValueError):
        checked_prefix(8, replace(prefix, timings=timings))


@pytest.mark.parametrize("field", ["label_wake_ns", "deferred_wake_ns"])
def test_even_one_nanosecond_before_the_return_based_floor_is_too_early(prefix, field):
    timing = prefix.timings[7]
    shortened = replace(timing, **{field: getattr(timing, field) - 1})
    timings = (*prefix.timings[:7], shortened, *prefix.timings[8:])
    with pytest.raises(ValueError):
        checked_prefix(8, replace(prefix, timings=timings))


def test_no_ninth_observation_can_have_woken_during_an_eighth_packet_assessment(prefix):
    final_poll = prefix.timings[7].second_poll_return_ns
    too_soon = replace(prefix.timings[8], observation_wake_ns=final_poll)
    timings = (*prefix.timings[:8], too_soon, *prefix.timings[9:])
    with pytest.raises(ValueError):
        checked_prefix(8, replace(prefix, timings=timings))
