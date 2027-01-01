"""Exercise profile plumbing with scripted receipts, inert methods and invented ticks."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from src.app import toy_component_profile as toy
from src.core.sleep_phase_timing import SleepPhaseTiming


def wrapper(profile, operation):
    host: Any = SimpleNamespace(
        hidden_dim=3, weight_input_hidden=SimpleNamespace(dtype="float64"), sleep_event=operation
    )
    return toy.ProfiledCircadianCalls(profile, host)


def event(performed=True):
    return SimpleNamespace(
        performed=performed,
        split_indices=(),
        pruned_indices=(),
        telemetry=SimpleNamespace(replay=SimpleNamespace(applied_examples=4, applied_updates=2))
        if performed
        else None,
    )


def test_injected_outer_clock_alone_preserves_the_original_signature():
    outer = Mock(side_effect=[3, 8, 16, 30])
    profile = toy.ToyComponentProfile(outer)
    receipt = event()
    calls = Mock(return_value=receipt)
    with profile.experiment():
        assert wrapper(profile, calls).sleep_event(force_sleep=True) is receipt
    calls.assert_called_once_with(force_sleep=True)
    report = profile.snapshot()
    assert outer.call_count == 4 and report["experiment"]["elapsed_ns"] == 27
    assert report["sleep_clock"] is None
    (row,) = report["calls"]
    assert row["elapsed_ns"] == 8 and row["sleep_phases"] == []
    assert row["replay_elapsed_ns"] is None and row["replay_updates"] == 2


def test_standard_clock_identity_supplies_a_timer_even_for_a_declined_call(monkeypatch):
    # Use the production identity branch with synthetic boundaries only.
    outer = Mock(side_effect=[40, 44])
    monkeypatch.setattr(toy, "perf_counter_ns", outer)
    profile = toy.ToyComponentProfile(clock=outer)
    receipt = event(False)
    calls = Mock(return_value=receipt)
    assert wrapper(profile, calls).sleep_event(force_sleep=False) is receipt
    timer = calls.call_args.kwargs["phase_timing"]
    assert type(timer) is SleepPhaseTiming
    calls.assert_called_once_with(force_sleep=False, phase_timing=timer)
    assert outer.call_count == 2
    report = profile.snapshot()
    assert report["sleep_clock"] == "perf_counter_ns"
    (row,) = report["calls"]
    assert row["performed"] is False and row["elapsed_ns"] == 4
    assert row["sleep_phases"] == [] and row["replay_elapsed_ns"] is None
    assert "replay_examples" not in row and "replay_updates" not in row


def test_phase_boundaries_are_independent_and_snapshots_are_detached():
    outer = Mock(side_effect=[20, 27, 96, 128])
    phases = Mock(side_effect=[1, 5, 6, 8, 8, 9, 12, 12])
    profile = toy.ToyComponentProfile(outer, sleep_clock=phases)
    receipt = event()
    timers = []

    def sleep(*, phase_timing, force_sleep):
        assert force_sleep and type(phase_timing) is SleepPhaseTiming
        timers.append(phase_timing)
        phase_timing._claim()
        for stage in ("split", "prune", "homeostasis", "replay"):
            phase_timing._wrap(stage, lambda: None)()
        return receipt

    with profile.experiment():
        assert wrapper(profile, sleep).sleep_event(force_sleep=True) is receipt
    assert outer.call_count == 4 and phases.call_count == 8
    report = profile.snapshot()
    assert report["clock"] == report["sleep_clock"] == "injected_ns"
    assert report["experiment"]["elapsed_ns"] == 108 and report["baseline_clock"] is None
    (row,) = report["calls"]
    assert row["elapsed_ns"] == 69 and row["raised"] is False
    assert row["replay_elapsed_ns"] == 0
    assert (row["replay_examples"], row["replay_updates"]) == (4, 2)
    expected = [
        {"stage": "split", "elapsed_ns": 4, "raised": False},
        {"stage": "prune", "elapsed_ns": 2, "raised": False},
        {"stage": "homeostasis", "elapsed_ns": 1, "raised": False},
        {"stage": "replay", "elapsed_ns": 0, "raised": False},
    ]
    assert row["sleep_phases"] == expected
    row["sleep_phases"][0]["stage"] = "changed"
    row["sleep_phases"].pop()
    assert profile.snapshot()["calls"][0]["sleep_phases"] == expected
    assert timers[0].snapshot() == expected


@pytest.mark.parametrize("end", [9, OSError("last boundary missing")])
def test_a_bad_replay_end_keeps_returned_counts_and_an_independent_outer_interval(end):
    phases = Mock(side_effect=[10, end])
    profile = toy.ToyComponentProfile(Mock(side_effect=[1, 9]), sleep_clock=phases)
    receipt = event()

    def sleep(*, phase_timing):
        phase_timing._claim()
        phase_timing._wrap("replay", lambda: None)()
        return receipt

    assert wrapper(profile, sleep).sleep_event() is receipt
    (row,) = profile.snapshot()["calls"]
    assert phases.call_count == 2
    assert row["elapsed_ns"] == 8 and row["raised"] is False
    assert row["sleep_phases"] == [{"stage": "replay", "elapsed_ns": None, "raised": False}]
    assert row["replay_elapsed_ns"] is None
    assert (row["replay_examples"], row["replay_updates"]) == (4, 2)


@pytest.mark.parametrize("stage", ["prune", "replay"])
def test_failure_keeps_only_reached_phases_and_the_original_exception(stage):
    outer = Mock(side_effect=[1, 12])
    phases = Mock(side_effect=[1, 2, 4, 7])
    profile = toy.ToyComponentProfile(outer, sleep_clock=phases)
    problem = RuntimeError("inert refusal")

    def refuse():
        raise problem

    def sleep(*, phase_timing):
        phase_timing._claim()
        phase_timing._wrap("split", lambda: None)()
        phase_timing._wrap(stage, refuse)()

    with pytest.raises(RuntimeError) as error:
        wrapper(profile, sleep).sleep_event()
    assert error.value is problem
    assert outer.call_count == 2 and phases.call_count == 4
    (row,) = profile.snapshot()["calls"]
    assert row["raised"] is True and row["elapsed_ns"] == 11
    assert "performed" not in row and "replay_updates" not in row
    assert row["replay_elapsed_ns"] is None
    expected = [
        {"stage": "split", "elapsed_ns": 1, "raised": False},
        {"stage": stage, "elapsed_ns": 3, "raised": True},
    ]
    assert row["sleep_phases"] == expected
    row["sleep_phases"][-1]["raised"] = False
    row["sleep_phases"].clear()
    assert profile.snapshot()["calls"][0]["sleep_phases"] == expected


def test_a_returned_replay_interval_survives_a_later_host_failure():
    profile = toy.ToyComponentProfile(
        Mock(side_effect=[5, 12]), sleep_clock=Mock(side_effect=[2, 6])
    )
    problem = RuntimeError("failure after replay")

    def sleep(*, phase_timing):
        phase_timing._claim()
        phase_timing._wrap("replay", lambda: None)()
        raise problem

    with pytest.raises(RuntimeError) as error:
        wrapper(profile, sleep).sleep_event()
    assert error.value is problem
    (row,) = profile.snapshot()["calls"]
    assert row["raised"] is True and row["replay_elapsed_ns"] == 4
    assert row["sleep_phases"] == [{"stage": "replay", "elapsed_ns": 4, "raised": False}]
    assert "replay_examples" not in row


def test_conflicting_timer_is_refused_before_the_host_or_clock():
    outer, phases, calls = Mock(), Mock(), Mock()
    profile = toy.ToyComponentProfile(outer, sleep_clock=phases)
    with pytest.raises(ValueError):
        wrapper(profile, calls).sleep_event(phase_timing=SleepPhaseTiming(phases))
    assert profile.snapshot()["calls"] == []
    calls.assert_not_called()
    outer.assert_not_called()
    phases.assert_not_called()
