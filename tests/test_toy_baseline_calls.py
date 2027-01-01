"""One fake epoch per case. Only scripted clocks and synthetic call ports."""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from src.app import experiment_runner as runner
from src.app.toy_component_profile import ToyComponentProfile


BP, PC, CPC = runner.TOY_MODEL_ORDER


@pytest.fixture
def rig(monkeypatch):
    batch: Any = SimpleNamespace(
        input=SimpleNamespace(shape=(1, 2), dtype="float64"), target=object()
    )
    events: list[str] = []
    error = RuntimeError("scripted training failure")
    clock = Mock(side_effect=[100, 105, 106, 114])
    decision_clock = Mock(side_effect=[20, 23])
    telemetry = SimpleNamespace(replay=SimpleNamespace(applied_examples=3, applied_updates=1))
    state = SimpleNamespace(
        fail=None, events=events, error=error, clock=clock, decision=decision_clock
    )

    def build(name, **kwargs):
        def train(**args):
            events.append(name)
            assert args.pop("input_batch") is batch.input
            assert args.pop("target_batch") is batch.target
            assert (
                args
                == {
                    BP: dict(learning_rate=0.1),
                    PC: dict(learning_rate=0.2, inference_steps=2, inference_learning_rate=0.3),
                    CPC: dict(learning_rate=0.4, inference_steps=3, inference_learning_rate=0.5),
                }[name]
            )
            if state.fail == name:
                raise error
            return {
                BP: SimpleNamespace(loss=11),
                PC: SimpleNamespace(energy=12),
                CPC: SimpleNamespace(energy=13),
            }[name]

        def sleep(**args):
            assert name == CPC
            events.append("sleep")
            return SimpleNamespace(
                old_hidden_dim=2,
                new_hidden_dim=2,
                performed=True,
                split_indices=(),
                pruned_indices=(),
                telemetry=telemetry,
            )

        return SimpleNamespace(
            hidden_dim=2,
            weight_input_hidden=SimpleNamespace(dtype="float64"),
            config=SimpleNamespace(sleep_mode="components"),
            should_trigger_sleep=lambda: True,
            train_epoch=train,
            sleep_event=sleep,
            get_layer_traffic=lambda: (),
            apply_neuron_proposals=lambda _: None,
        )

    def describe(owner, decision, *, completed_epoch, result, attempt_seconds):
        assert completed_epoch == 1 and attempt_seconds == 3
        assert result.telemetry is telemetry
        return telemetry

    monkeypatch.setattr(runner, "BackpropMLP", lambda **kw: build(BP, **kw))
    monkeypatch.setattr(runner, "PredictiveCodingNetwork", lambda **kw: build(PC, **kw))
    monkeypatch.setattr(runner, "CircadianPredictiveCodingNetwork", lambda **kw: build(CPC, **kw))
    monkeypatch.setattr(runner, "perf_counter", decision_clock)
    monkeypatch.setattr(
        runner,
        "decide_sleep_attempt",
        lambda **kw: SimpleNamespace(attempted=True, force_sleep=True),
    )
    monkeypatch.setattr(runner, "describe_unguarded_numpy_sleep_decision", describe)

    def run(profile, order=runner.TOY_MODEL_ORDER):
        result = runner._train_toy_models(
            config=runner.ExperimentConfig(
                epoch_count=1,
                hidden_dim=2,
                model_order=order,
                backprop_learning_rate=0.1,
                pc_learning_rate=0.2,
                pc_inference_steps=2,
                pc_inference_learning_rate=0.3,
                circadian_learning_rate=0.4,
                circadian_inference_steps=3,
                circadian_inference_learning_rate=0.5,
            ),
            policy=SimpleNamespace(propose=lambda _: ()),
            train_data=batch,
            validation_data=None,
            component_profile=profile,
        )
        assert events == [*order, "sleep"]
        assert result.losses == ([11], [12], [13])
        assert result.sleep.events == (telemetry,) and result.sleep.event_count == 1
        assert decision_clock.call_count == 2

    state.run = run
    return state


def row(stage, elapsed, raised=False):
    return dict(stage=stage, epoch=1, raised=raised, elapsed_ns=elapsed)


def completed(rig, profile):
    snap = profile.snapshot()
    assert rig.clock.call_count == 4
    assert snap["data_stages"] == []
    assert snap["call_counts"] == {"wake": 1, "sleep": 1}
    assert snap["missing_call_intervals"] == 0
    wake, sleep = snap["calls"]
    assert (wake["stage"], wake["elapsed_ns"], wake["inference_steps"]) == ("wake", 5, 3)
    assert (sleep["stage"], sleep["elapsed_ns"]) == ("sleep", 8)
    assert sleep["replay_elapsed_ns"] is None
    assert (sleep["replay_examples"], sleep["replay_updates"]) == (3, 1)
    assert snap["baseline_counts"] == {BP: 1, PC: 1}
    return snap


def test_boundaries_follow_custom_order_and_snapshots_own_their_rows(rig):
    samples: list[tuple[str, ...]] = []
    ticks = iter((10, 11, 20, 24))

    def baseline():
        samples.append(tuple(rig.events))
        return next(ticks)

    profile = ToyComponentProfile(rig.clock, baseline_clock=baseline)
    rig.run(profile, order=(PC, CPC, BP))
    assert samples == [(), (PC,), (PC, CPC), (PC, CPC, BP)]
    snap = completed(rig, profile)
    assert snap["baseline_clock"] == "injected_ns"
    assert snap["baseline_calls"] == [row(PC, 1), row(BP, 4)]
    assert snap["missing_baseline_intervals"] == 0
    snap["baseline_calls"][0]["elapsed_ns"] = 999
    snap["baseline_counts"].clear()
    again = profile.snapshot()
    assert again["baseline_calls"] == [row(PC, 1), row(BP, 4)]
    assert again["baseline_counts"] == {PC: 1, BP: 1}


def test_absent_observer_delegates_without_wrapping_circadian_calls(rig, monkeypatch):
    monkeypatch.setattr(runner, "ProfiledCircadianCalls", Mock(side_effect=AssertionError))
    rig.run(None)
    rig.clock.assert_not_called()


def test_old_injected_primary_has_no_extra_clock_reads(rig):
    profile = ToyComponentProfile(rig.clock)
    rig.run(profile)
    snap = completed(rig, profile)
    assert snap["baseline_clock"] is None
    assert snap["baseline_calls"] == [row(BP, None), row(PC, None)]
    assert snap["missing_baseline_intervals"] == 2


@pytest.mark.parametrize(
    "ticks,first,second",
    [
        ((True, 5, 6, -1), None, None),
        ((RuntimeError("clock"), 3, 3, 3), None, 0),
        ((4, 6, 8, 7), 2, None),
    ],
)
def test_invalid_secondary_clock_is_local_and_equal_ticks_are_valid(rig, ticks, first, second):
    baseline = Mock(side_effect=ticks)
    profile = ToyComponentProfile(rig.clock, baseline_clock=baseline)
    rig.run(profile)
    snap = completed(rig, profile)
    assert baseline.call_count == 4
    assert snap["baseline_calls"] == [row(BP, first), row(PC, second)]
    assert snap["missing_baseline_intervals"] == (first, second).count(None)


@pytest.mark.parametrize("failed", [BP, PC])
def test_failure_preserves_exact_error_and_attempted_prefix(rig, failed):
    rig.fail = failed
    baseline = Mock(side_effect=[1, 3, 5, 8])
    profile = ToyComponentProfile(rig.clock, baseline_clock=baseline)
    with pytest.raises(RuntimeError) as caught:
        rig.run(profile)
    assert caught.value is rig.error
    prefix = [BP] if failed == BP else [BP, PC]
    assert rig.events == prefix
    assert baseline.call_count == 2 * len(prefix)
    rig.clock.assert_not_called()
    rig.decision.assert_not_called()
    snap = profile.snapshot()
    assert snap["baseline_calls"] == (
        [row(BP, 2, True)] if failed == BP else [row(BP, 2), row(PC, 3, True)]
    )
    assert snap["baseline_counts"] == dict.fromkeys(prefix, 1)
    assert snap["missing_baseline_intervals"] == 0
    assert snap["calls"] == [] and snap["call_counts"] == {}
