"""Scripted receipts and CLI admission only. No datasets, learner construction or fits."""

import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest

from src.adapters import cli
from src.app import experiment_runner as runner
from src.app.toy_component_profile import ProfiledCircadianCalls, ToyComponentProfile


def _clock(*ticks: Any):
    iterator = iter(ticks)

    def read() -> int:
        tick = next(iterator)
        if isinstance(tick, Exception):
            raise tick
        return tick

    return read


class _Script:
    hidden_dim = 3
    config = SimpleNamespace(sleep_mode="legacy")
    weight_input_hidden = SimpleNamespace(dtype="float64")

    def __init__(self, **kwargs):
        self.calls = []

    def train_epoch(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(energy=0.5, loss=0.25)

    def sleep_event(self, **kwargs):
        self.calls.append(kwargs)
        self.hidden_dim = 5
        return SimpleNamespace(
            performed=True,
            split_indices=(0, 1),
            pruned_indices=(),
            old_hidden_dim=3,
            new_hidden_dim=5,
            telemetry=SimpleNamespace(
                replay=SimpleNamespace(applied_examples=4, applied_updates=1)
            ),
        )

    def get_layer_traffic(self):
        return ()

    def apply_neuron_proposals(self, proposals):
        assert proposals == ()


@pytest.mark.parametrize("enabled", [False, True])
def test_scripted_train_route_records_inclusive_and_nested_calls(monkeypatch, enabled):
    for name in ("BackpropMLP", "PredictiveCodingNetwork", "CircadianPredictiveCodingNetwork"):
        monkeypatch.setattr(runner, name, _Script)
    monkeypatch.setattr(runner, "perf_counter", _clock(0, 1))
    monkeypatch.setattr(runner, "describe_unguarded_numpy_sleep_decision", lambda *a, **kw: None)
    profile = ToyComponentProfile(_clock(100, 105, 115, 122, 167, 180, 192, 210))
    batch: Any = SimpleNamespace(
        input=SimpleNamespace(shape=(7, 2), dtype="float64"), target=object()
    )
    config = runner.ExperimentConfig(epoch_count=2, circadian_sleep_interval=1)
    monkeypatch.setattr(
        runner,
        "decide_sleep_attempt",
        lambda **kw: SimpleNamespace(attempted=kw["completed_epochs"] == 1, force_sleep=True),
    )
    with profile.experiment() if enabled else nullcontext():
        outcome = runner._train_toy_models(
            config=config,
            policy=SimpleNamespace(propose=lambda _: ()),
            train_data=batch,
            validation_data=None,
            component_profile=profile if enabled else None,
        )
    model = outcome.circadian_model
    assert type(model) is _Script
    assert model.calls[0]["input_batch"] is batch.input
    assert model.calls[0]["target_batch"] is batch.target
    assert model.calls[1]["epoch_progress"].completed_epochs == 1
    assert model.calls[2] == model.calls[0]
    assert outcome.losses == ([0.25, 0.25], [0.5, 0.5], [0.5, 0.5])
    report = profile.snapshot()
    if not enabled:
        assert report["calls"] == [] and report["experiment"] == {}
        return
    assert report["experiment"]["elapsed_ns"] == 110
    assert report["call_counts"] == {"wake": 2, "sleep": 1}
    assert report["missing_call_intervals"] == 0
    wake, sleep, changed = report["calls"]
    assert [r["elapsed_ns"] for r in report["calls"]] == [10, 45, 12]
    assert [r["epoch"] for r in report["calls"]] == [1, 1, 2]
    assert wake["previous_wake_width"] is None and wake["batch_rows"] == 7
    assert wake["width_changed_since_wake"] is None
    assert wake["weight_dtype"] == wake["input_dtype"] == "float64"
    assert wake["inference_steps"] == config.circadian_inference_steps
    assert (sleep["width_before"], sleep["width_after"]) == (3, 5)
    assert (sleep["replay_examples"], sleep["replay_updates"]) == (4, 1)
    assert sleep["replay_elapsed_ns"] is None
    assert changed["previous_wake_width"] == 3 and changed["width_before"] == 5
    assert changed["width_changed_since_wake"] is True
    assert report["recompilations"] is None
    report["calls"][0]["weight_dtype"] = "changed"
    assert profile.snapshot()["calls"][0]["weight_dtype"] == "float64"


@pytest.mark.parametrize("bad", [True, None, 9, -2, 1.0, OSError("clock unavailable")])
def test_clock_fault_cannot_change_operation_or_create_a_zero_sample(bad):
    profile = ToyComponentProfile(_clock(10, bad, 20, 20))
    model: Any = _Script()
    calls = ProfiledCircadianCalls(profile, model)
    result = calls.sleep_event(force_sleep=True)
    assert result.performed
    assert calls.sleep_event(force_sleep=False).performed
    assert model.calls == [{"force_sleep": True}, {"force_sleep": False}]
    report = profile.snapshot()
    assert report["missing_call_intervals"] == 1
    assert [r["elapsed_ns"] for r in report["calls"]] == [None, 0]


def test_primary_failure_keeps_identity_and_incomplete_observations():
    problem = RuntimeError("original call failed")

    def fail(**kwargs):
        raise problem

    model: Any = SimpleNamespace(
        hidden_dim=3, weight_input_hidden=SimpleNamespace(dtype="float64"), sleep_event=fail
    )
    profile = ToyComponentProfile(_clock(1, 2, OSError(), 5))
    with pytest.raises(RuntimeError) as raised:
        with profile.experiment():
            ProfiledCircadianCalls(profile, model).sleep_event()
    assert raised.value is problem
    report = profile.snapshot()
    assert report["experiment"]["raised"] and report["experiment"]["elapsed_ns"] == 4
    assert report["calls"][0]["raised"] and report["calls"][0]["elapsed_ns"] is None
    assert "replay_examples" not in report["calls"][0]
    with pytest.raises(ValueError, match="fresh"):
        with profile.experiment():
            pytest.fail("reused profile")


def test_attempted_sleep_that_does_no_work_is_still_observed():
    event = SimpleNamespace(performed=False, split_indices=(), pruned_indices=(), telemetry=None)
    model: Any = SimpleNamespace(
        hidden_dim=4,
        weight_input_hidden=SimpleNamespace(dtype="float64"),
        sleep_event=lambda **kw: event,
    )
    profile = ToyComponentProfile(_clock(OSError(), 7, 10, 13))
    with profile.experiment():
        assert ProfiledCircadianCalls(profile, model).sleep_event() is event
    report = profile.snapshot()
    assert report["experiment"]["elapsed_ns"] is None
    assert report["calls"][0]["elapsed_ns"] == 3
    assert report["calls"][0]["performed"] is False
    assert "replay_examples" not in report["calls"][0]


@pytest.mark.parametrize(
    "extra",
    [
        ["--mode", "indepth"],
        ["--protocol-id", runner.TOY_LEGACY_PROTOCOL],
        ["--run-state", "reserved.json"],
        ["--checkpoint", "reserved.bin"],
        ["--max-training-updates", "1"],
    ],
)
def test_cli_rejects_other_paths_before_execution(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["toy", "--profile-components", *extra])
    monkeypatch.setattr(cli, "run_experiment", lambda **kw: pytest.fail("baseline call"))
    monkeypatch.setattr(cli, "run_budgeted_toy_cli", lambda **kw: pytest.fail("budgeted call"))
    monkeypatch.setattr(cli, "run_indepth_comparison", lambda **kw: pytest.fail("comparison call"))
    with pytest.raises(SystemExit) as rejected:
        cli.main()
    assert rejected.value.code == 2


@pytest.mark.parametrize("enabled", [False, True])
def test_optional_cli_wiring_preserves_result_and_default_call(monkeypatch, capsys, enabled):
    profile = ToyComponentProfile(_clock(2, 19))
    sentinel = object()
    seen = []

    def body(*args):
        seen.append(args)
        return sentinel

    monkeypatch.setattr(runner, "_run_experiment_body", body)
    monkeypatch.setattr(cli, "ToyComponentProfile", lambda: profile)
    monkeypatch.setattr(
        cli, "format_experiment_result", lambda result: "ok" if result is sentinel else "wrong"
    )
    monkeypatch.setattr(sys, "argv", ["toy"] + (["--profile-components"] if enabled else []))
    cli.main()
    out, err = capsys.readouterr()
    assert out == "ok\n" and len(seen) == 1
    if enabled:
        assert seen[0][-1] is profile
        assert json.loads(err)["experiment"]["elapsed_ns"] == 17
    else:
        assert len(seen[0]) == 5 and err == ""


@pytest.mark.parametrize(
    "options",
    [
        {"checkpoint_store": object()},
        {"execution_budget": object()},
        {"adaptation_policy": object()},
    ],
)
def test_application_rejects_profile_before_source_access(monkeypatch, options):
    monkeypatch.setattr(runner, "_run_experiment_body", lambda *args: pytest.fail("entered runner"))
    with pytest.raises(ValueError, match="ordinary"):
        runner.run_experiment(
            runner.ExperimentConfig(), component_profile=ToyComponentProfile(_clock()), **options
        )
