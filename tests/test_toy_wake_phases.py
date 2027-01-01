"""Profile dispatch on literal shapes, inert methods and scripted ticks only."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from src.app import toy_component_profile as toy
from src.core.sleep_phase_timing import SleepPhaseTiming
from src.core.wake_phase_timing import WakePhaseTiming


def _calls(profile, wake, sleep=None):
    fake: Any = SimpleNamespace(
        hidden_dim=3,
        weight_input_hidden=SimpleNamespace(dtype="float64"),
        train_epoch=wake,
        sleep_event=sleep,
    )
    return toy.ProfiledCircadianCalls(profile, fake)


def _batch() -> Any:
    return SimpleNamespace(shape=(2, 4), dtype="float32")


@pytest.mark.parametrize("other_clocks", [False, True])
def test_custom_outer_sequence_preserves_legacy_signature_with_or_without_other_timers(
    other_clocks,
):
    outer = Mock(side_effect=[1, 3, 9, 15])
    sleep = Mock()
    baseline = Mock()
    options = {"sleep_clock": sleep, "baseline_clock": baseline} if other_clocks else {}
    profile = toy.ToyComponentProfile(outer, **options)
    batch, target, receipt = _batch(), object(), object()
    wake = Mock(return_value=receipt)
    with profile.experiment():
        assert (
            _calls(profile, wake).train_epoch(
                input_batch=batch, inference_steps=3, target_batch=target
            )
            is receipt
        )
    wake.assert_called_once_with(input_batch=batch, inference_steps=3, target_batch=target)
    snapshot = profile.snapshot()
    (row,) = snapshot["calls"]
    assert snapshot["wake_clock"] is None and snapshot["experiment"]["elapsed_ns"] == 14
    assert row["elapsed_ns"] == 6 and row["wake_phases"] == []
    assert "sleep_phases" not in row and "replay_elapsed_ns" not in row
    assert outer.call_count == 4
    sleep.assert_not_called()
    baseline.assert_not_called()


@pytest.mark.parametrize("override", [False, True])
def test_standard_clock_branch_uses_a_wake_timer_and_respects_explicit_override(
    monkeypatch, override
):
    # Exercise identity-based defaults without reading a real clock.
    outer = Mock(side_effect=[0, 1, 7, 10] if not override else [0, 10])
    separate = Mock(side_effect=[4, 4])
    monkeypatch.setattr(toy, "perf_counter_ns", outer)
    profile = toy.ToyComponentProfile(outer, wake_clock=separate if override else None)
    batch, reply = _batch(), object()

    def operation(*, input_batch, inference_steps, phase_timing):
        assert input_batch is batch and inference_steps == 2
        assert type(phase_timing) is WakePhaseTiming
        phase_timing._claim()
        phase_timing._start("relaxation")
        phase_timing._finish(False)
        return reply

    assert _calls(profile, operation).train_epoch(input_batch=batch, inference_steps=2) is reply
    report = profile.snapshot()
    assert report["wake_clock"] == ("injected_ns" if override else "perf_counter_ns")
    (row,) = report["calls"]
    assert row["wake_phases"] == [
        {"stage": "relaxation", "elapsed_ns": 0 if override else 6, "raised": False}
    ]
    assert row["elapsed_ns"] == 10
    assert outer.call_count == (2 if override else 4)
    assert separate.call_count == (2 if override else 0)


def test_fresh_wake_timers_keep_their_own_boundaries_across_an_intervening_sleep():
    outer = Mock(side_effect=[4, 9, 40, 47, 90, 120, 190, 203])
    nested = Mock(side_effect=[1, 3, 3, 8, 7, 8, 9, 10])
    sleep = Mock(side_effect=[11, 15])
    profile = toy.ToyComponentProfile(outer, wake_clock=nested, sleep_clock=sleep)
    receipt = object()
    event = SimpleNamespace(performed=True, split_indices=(), pruned_indices=(), telemetry=None)
    timers: list[WakePhaseTiming] = []

    def wake(*, input_batch, inference_steps, phase_timing):
        assert type(phase_timing) is WakePhaseTiming
        timers.append(phase_timing)
        phase_timing._claim()
        phase_timing._start("relaxation")
        phase_timing._start("update")
        phase_timing._start("bookkeeping")
        phase_timing._finish(False)
        return receipt

    def replay(*, phase_timing):
        assert type(phase_timing) is SleepPhaseTiming
        phase_timing._claim()
        phase_timing._wrap("replay", lambda: None)()
        return event

    calls = _calls(profile, wake, replay)
    with profile.experiment():
        assert calls.train_epoch(input_batch=_batch(), inference_steps=1) is receipt
        assert calls.sleep_event() is event
        assert calls.train_epoch(input_batch=_batch(), inference_steps=2) is receipt
    report = profile.snapshot()
    first, middle, last = report["calls"]
    assert report["experiment"]["elapsed_ns"] == 199
    assert report["call_counts"] == {"wake": 2, "sleep": 1}
    assert report["wake_clock"] == report["sleep_clock"] == "injected_ns"
    assert [row["elapsed_ns"] for row in report["calls"]] == [31, 43, 70]
    assert (first["epoch"], middle["epoch"], last["epoch"]) == (1, 1, 2)
    assert middle["replay_elapsed_ns"] == 4 and "wake_phases" not in middle
    assert last["previous_wake_width"] == 3 and last["width_changed_since_wake"] is False
    assert first["wake_phases"] == [
        {"stage": "relaxation", "elapsed_ns": 2, "raised": False},
        {"stage": "update", "elapsed_ns": 0, "raised": False},
        {"stage": "bookkeeping", "elapsed_ns": 5, "raised": False},
    ]
    assert timers[0] is not timers[1]
    assert [row["elapsed_ns"] for row in last["wake_phases"]] == [1, 1, 1]
    assert (outer.call_count, nested.call_count, sleep.call_count) == (8, 8, 2)
    first["wake_phases"][1]["elapsed_ns"] = 777
    first["wake_phases"].clear()
    assert profile.snapshot()["calls"][0]["wake_phases"] == timers[0].snapshot()
    assert timers[0].snapshot()[1]["elapsed_ns"] == 0


@pytest.mark.parametrize("missing", [OSError("missing"), 2])
def test_lost_shared_boundary_leaves_outer_and_later_stage_available(missing):
    clock = Mock(side_effect=[3, missing, 8, 8])
    outer = Mock(side_effect=[5, 23])
    profile = toy.ToyComponentProfile(outer, wake_clock=clock)

    def wake(*, phase_timing, **kwargs):
        phase_timing._claim()
        phase_timing._start("relaxation")
        phase_timing._start("update")
        phase_timing._start("bookkeeping")
        phase_timing._finish(False)

    assert _calls(profile, wake).train_epoch(input_batch=_batch(), inference_steps=1) is None
    report = profile.snapshot()
    (row,) = report["calls"]
    assert (outer.call_count, clock.call_count) == (2, 4)
    assert report["missing_call_intervals"] == 0 and row["elapsed_ns"] == 18
    assert row["wake_phases"] == [
        {"stage": "relaxation", "elapsed_ns": None, "raised": False},
        {"stage": "update", "elapsed_ns": None, "raised": False},
        {"stage": "bookkeeping", "elapsed_ns": 0, "raised": False},
    ]


@pytest.mark.parametrize("reached", [0, 1, 2, 3])
def test_only_reached_prefix_survives_stub_refusal(reached):
    clock = Mock(side_effect=[1, 6, 9, 11])
    outer = Mock(side_effect=[3, 34])
    profile = toy.ToyComponentProfile(outer, wake_clock=clock)
    stages = ("relaxation", "update", "bookkeeping")
    stop = RuntimeError("inert refusal")

    def wake(*, phase_timing, **kwargs):
        phase_timing._claim()
        for stage in stages[:reached]:
            phase_timing._start(stage)
        phase_timing._finish(True)
        raise stop

    with pytest.raises(RuntimeError) as caught:
        _calls(profile, wake).train_epoch(input_batch=_batch(), inference_steps=1)
    assert caught.value is stop
    (row,) = profile.snapshot()["calls"]
    assert row["raised"] is True and row["elapsed_ns"] == 31
    assert "width_after" not in row
    assert row["wake_phases"] == [
        {"stage": stage, "elapsed_ns": (5, 3, 2)[i], "raised": i + 1 == reached}
        for i, stage in enumerate(stages[:reached])
    ]
    assert outer.call_count == 2 and clock.call_count == (reached + 1 if reached else 0)


def test_conflicting_observer_cannot_spend_a_tick_or_advance_the_wake_epoch():
    outer, nested = Mock(side_effect=[1, 3]), Mock()
    profile = toy.ToyComponentProfile(outer, wake_clock=nested)
    wake = Mock(return_value=object())
    calls = _calls(profile, wake)
    with pytest.raises(ValueError, match="phase_timing"):
        calls.train_epoch(input_batch=_batch(), inference_steps=1, phase_timing=None)
    wake.assert_not_called()
    outer.assert_not_called()
    nested.assert_not_called()
    assert profile.snapshot()["calls"] == []
    assert calls.train_epoch(input_batch=_batch(), inference_steps=1) is wake.return_value
    (row,) = profile.snapshot()["calls"]
    assert row["epoch"] == 1 and row["previous_wake_width"] is None
    assert row["wake_phases"] == [] and row["elapsed_ns"] == 2
    assert outer.call_count == 2 and wake.call_count == 1
    nested.assert_not_called()
