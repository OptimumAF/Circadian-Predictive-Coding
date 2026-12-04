"""Stationary noisy public frames through the ordinary delayed BP path."""

from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.run_sensor_drift_demo import main
from src.adapters import sensor_drift_demo as demo
from src.app.sensor_monitoring import SensorMonitoring
from src.core.sensor_stream import make_sensor_stream
from test_sensor_monitoring_integration import FakeLearner
from test_sensor_monitoring_integration import fake_ports as fake_ports
from test_stationary_sensor_demo import captured_training as captured_training
from test_stationary_sensor_demo import forbidden


OPTIONS = dict(stationary=True, stationary_noise=True, monitoring=True)
FLAGS = ["--stationary", "--monitoring", "--stationary-noise"]


def test_should_generate_reproducible_unique_frames_with_unchanged_labels():
    original_random = np.random.get_state()
    noisy = make_sensor_stream(stationary=True, stationary_noise=True)
    repeated = make_sensor_stream(stationary=True, stationary_noise=True)
    clean = make_sensor_stream(stationary=True)
    following_random = np.random.get_state()
    assert isinstance(original_random, tuple) and isinstance(following_random, tuple)
    assert original_random[0] == following_random[0]
    np.testing.assert_array_equal(original_random[1], following_random[1])
    assert original_random[2:] == following_random[2:]
    assert len(noisy) == len(repeated) == len(clean) == 12
    rng = np.random.default_rng(83971)
    for batch, again, control in zip(noisy, repeated, clean, strict=True):
        np.testing.assert_array_equal(batch.features, again.features)
        np.testing.assert_array_equal(
            batch.features, control.features + rng.uniform(-0.025, 0.025, (4, 16))
        )
        np.testing.assert_array_equal(batch.targets, control.targets)
        tiles = batch.features.reshape(4, 4, 4)
        brighter_right = tiles[:, :, 2:].mean((1, 2)) > tiles[:, :, :2].mean((1, 2))
        np.testing.assert_array_equal(brighter_right[:, None], batch.targets)
        assert not np.shares_memory(batch.features, again.features)
        assert not np.shares_memory(batch.targets, again.targets)
    all_frames = np.concatenate([batch.features for batch in noisy])
    assert len(np.unique(all_frames, axis=0)) == 48
    assert not set(map(tuple, all_frames)) & set(map(tuple, clean[0].features))
    assert not np.shares_memory(noisy[0].features, noisy[1].features)
    assert not np.shares_memory(noisy[0].targets, noisy[1].targets)


@pytest.mark.parametrize("flag", [None, 1, "true", np.bool_(True)])
def test_should_refuse_implicit_noise_mode(flag):
    with pytest.raises(ValueError, match="stationary noise"):
        make_sensor_stream(stationary=True, stationary_noise=flag)
    with pytest.raises(ValueError, match="exact bools"):
        demo.describe_protocol(stationary=True, stationary_noise=flag, monitoring=True)


@pytest.mark.parametrize(
    "override",
    [
        {"stationary": False},
        {"monitoring": False},
        {"method": "pc"},
        {"method": "observation_memory_fifo"},
        {"scheduled": True},
        {"replay": True},
        {"incident_replay": True},
        {"heldout": True},
        {"learnability": True},
        {"contrast_inversion": True},
        {"gradual_brightness": True},
        {"low_data_inversion": True},
        {"three_context": True},
    ],
)
def test_should_refuse_out_of_protocol_compositions_before_fixture(monkeypatch, override):
    monkeypatch.setattr("src.core.sensor_stream.make_sensor_stream", forbidden)
    monkeypatch.setattr("src.adapters.sensor_learners.build_sensor_learner", forbidden)
    options = {**OPTIONS, **override}
    with pytest.raises(ValueError):
        demo.describe_protocol(**options)
    with pytest.raises(ValueError):
        demo.run_demo(**options)


@pytest.mark.parametrize(
    "arguments",
    [
        ["--stationary-noise", "--monitoring"],
        ["--stationary-noise", "--stationary"],
        [*FLAGS, "--method", "neutral_cpc"],
        [*FLAGS, "--replay"],
        [*FLAGS, "--heldout"],
    ],
)
def test_should_refuse_unsupported_cli_before_adapter(monkeypatch, arguments):
    monkeypatch.setattr(demo, "run_demo", forbidden)
    monkeypatch.setattr(demo, "describe_protocol", forbidden)
    with pytest.raises(SystemExit) as stopped:
        main(arguments)
    assert stopped.value.code == 2


def test_should_describe_only_the_selected_noise_condition(monkeypatch, capsys):
    clean = deepcopy(demo.describe_protocol(stationary=True, monitoring=True))
    monkeypatch.setattr(demo, "run_demo", forbidden)
    monkeypatch.setattr("src.core.sensor_stream.make_sensor_stream", forbidden)
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    assert main(["--describe", *FLAGS]) == 0
    selected = json.loads(capsys.readouterr().out)
    assert selected["protocol"] == "sensor_stationary_noise_prearrival_monitoring_bp_v1"
    assert selected["stationary_noise"] == {
        "generator": "numpy.default_rng",
        "seed": 83971,
        "uniform_range": [-0.025, 0.025],
    }
    assert {key for key in selected if selected.get(key) != clean.get(key)} == {
        "fixture",
        "limitations",
        "protocol",
        "stationary_noise",
    }
    assert demo.describe_protocol(stationary=True, monitoring=True) == clean


def test_should_observe_unique_forecasts_before_arrival_and_report_only_stationary_alarms(
    fake_ports, captured_training, tmp_path, capsys
):
    output = tmp_path / "noisy.json"
    assert main([*FLAGS, "--output", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "complete"
    report = json.loads(output.read_bytes())
    assert report["source_unchanged"] is report["actor_unchanged"] is True
    assert report["stream"]["evaluation_scope"] == "training_only"
    assert report["stream"]["score_forward_calls"] == 0
    assert report["charged_training_updates"] == 12
    assert report["diagnostics"]["prediction_calls_completed"] == 12
    assert report["diagnostics"]["prediction_rows_completed"] == 48
    rows = report["rows"]
    assert len(rows) == 12
    assert [row["feature_tick"] for row in rows] == list(range(12))
    assert [row["label_tick"] for row in rows] == list(range(2, 14))
    assert [row["prediction_state_updates"] for row in rows] == [0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    forecasts = [event for event in FakeLearner.trace if event[0] == "predict"]
    fits = [event for event in FakeLearner.trace if event[0] == "train"]
    assert len(forecasts) == len(fits) == len(captured_training) == 12
    for prediction, train, batch in zip(forecasts, fits, captured_training, strict=True):
        assert batch.context == "A" and batch.role == "train"
        np.testing.assert_array_equal(prediction[2], batch.features)
        np.testing.assert_array_equal(train[2], batch.features)
        np.testing.assert_array_equal(train[3], batch.targets)
    assert len(np.unique(np.concatenate([event[2] for event in forecasts]), axis=0)) == 48
    monitor = report["sensor_monitoring"]
    assert monitor["complete"] is True
    assert monitor["native_forward_calls"] == 0
    alarms = monitor["false_alarms"]
    assert alarms["stationary_A"]["monitoring_batches"] == 8
    assert (
        alarms["pre_shift_A"]["monitoring_batches"]
        == alarms["post_return_A"]["monitoring_batches"]
        == 0
    )
    assert all(phase["status"] == "not_applicable" for phase in monitor["recovery"].values())


def test_should_keep_paid_prefix_when_stationary_noise_observer_fails(monkeypatch, fake_ports):
    original = SensorMonitoring.observe

    def fail_on_seventh(self, tick, *args):
        if tick == 6:
            raise RuntimeError("stationary noise observer refused seventh arrival")
        return original(self, tick, *args)

    monkeypatch.setattr(SensorMonitoring, "observe", fail_on_seventh)
    report = demo.run_demo(stationary=True, stationary_noise=True, monitoring=True)
    assert report["status"] == "incomplete"
    assert "stationary noise observer refused" in report["reason"]
    assert report["charged_training_updates"] == 7
    assert report["diagnostics"]["prediction_calls_completed"] == 9
    assert report["pending_prediction_batches"] == 2
    assert report["sensor_monitoring"]["metrics_batches_completed"] == 6
    assert report["sensor_monitoring"]["false_alarms"]["stationary_A"]["monitoring_batches"] == 2
