"""Detached checks on one shared manual-clock ledger without repeating callbacks."""

from dataclasses import replace

import pytest

from scripts.feedback_completion import checked_completion


def _with_stamp(inputs, index, stamp):
    guards = inputs["guards"]
    checked = guards.checked_ns
    stamps = (*checked[:index], stamp, *checked[index + 1 :])
    return {**inputs, "guards": replace(guards, checked_ns=stamps)}


def test_guard_can_finish_at_the_next_observation_wake(completed):
    inputs = completed.inputs
    wake = inputs["work"].timings[8].observation_wake_ns
    assert checked_completion(**_with_stamp(inputs, 0, wake)) is True


def test_guard_cannot_finish_before_its_own_commit(completed):
    inputs = completed.inputs
    poll = inputs["work"].timings[7].first_poll_return_ns
    with pytest.raises(ValueError):
        checked_completion(**_with_stamp(inputs, 0, poll - 1))


def test_guard_cannot_extend_one_nanosecond_into_the_next_packet(completed):
    inputs = completed.inputs
    wake = inputs["work"].timings[8].observation_wake_ns
    with pytest.raises(ValueError):
        checked_completion(**_with_stamp(inputs, 0, wake + 1))


def test_last_guard_must_finish_strictly_before_the_deadline(completed):
    inputs = completed.inputs
    with pytest.raises(ValueError):
        checked_completion(**_with_stamp(inputs, 63, inputs["deadline_ns"]))


def test_integral_float_is_not_a_checked_clock_reading(completed):
    inputs = completed.inputs
    stamp = inputs["guards"].checked_ns[31]
    with pytest.raises(ValueError):
        checked_completion(**_with_stamp(inputs, 31, float(stamp)))


def test_last_verdict_alone_cannot_replace_a_missing_stamp(completed):
    inputs = completed.inputs
    guards = inputs["guards"]
    inputs["guards"] = replace(guards, checked_ns=guards.checked_ns[:-1])
    with pytest.raises(ValueError):
        checked_completion(**inputs)


@pytest.mark.parametrize(("field", "count"), [("attempted", 257), ("returned", 255)])
def test_require_all_and_only_the_charged_predictions(completed, field, count):
    inputs = completed.inputs
    inputs[field] = count
    with pytest.raises(ValueError):
        checked_completion(**inputs)


@pytest.mark.parametrize(("field", "count"), [("attempted", 65), ("returned", 63)])
def test_guard_charges_must_match_even_when_all_stamps_survive(completed, field, count):
    inputs = completed.inputs
    inputs["guards"] = replace(inputs["guards"], **{field: count})
    with pytest.raises(ValueError):
        checked_completion(**inputs)


def test_reports_cannot_replace_a_missing_sink_return(completed):
    inputs = completed.inputs
    inputs["work"] = replace(inputs["work"], sink_returned=511)
    with pytest.raises(ValueError):
        checked_completion(**inputs)


def test_recommendation_cannot_contradict_the_last_checked_verdict(completed):
    inputs = completed.inputs
    inputs["guards"] = replace(inputs["guards"], recommendation=False)
    with pytest.raises(ValueError):
        checked_completion(**inputs)


def test_integer_one_cannot_stand_in_for_an_accepted_verdict(completed):
    inputs = completed.inputs
    guards = inputs["guards"]
    inputs["guards"] = replace(guards, verdicts=(*guards.verdicts[:-1], 1))
    with pytest.raises(ValueError):
        checked_completion(**inputs)
