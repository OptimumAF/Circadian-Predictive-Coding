"""Resource-free recipe/CLI checks; the one native qualification is recorded separately."""

import json

import pytest

from scripts.run_sensor_drift_demo import main
from src.adapters import sensor_drift_demo
from src.adapters.sensor_drift_demo import describe_protocol


def test_should_describe_fixed_bp_delayed_recipe_without_claiming_comparison(capsys):
    assert main(["--describe"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == describe_protocol()
    assert report["training_updates"] == report["diagnostic_forward_calls"] == 12
    assert report["training_rows"] == report["diagnostic_forward_rows"] == 48
    assert report["seed"] == 17 and report["label_delay"] == 2
    assert report["comparison"] is report["final_evaluation"] is False


def test_should_refuse_existing_output_before_any_model_work(tmp_path):
    path = tmp_path / "prior.json"
    path.write_text("original", encoding="utf8")
    with pytest.raises(SystemExit):
        main(["--output", str(path)])
    assert path.read_text(encoding="utf8") == "original"


def test_should_refuse_describe_with_output(tmp_path):
    with pytest.raises(SystemExit):
        main(["--describe", "--output", str(tmp_path / "new.json")])
    assert not (tmp_path / "new.json").exists()


def test_should_describe_the_gradual_schedule_with_the_original_label_delay(capsys):
    assert main(["--describe", "--gradual-brightness"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["protocol"] == "sensor_brightness_prearrival_bp_gradual_v1"
    assert report["brightness_offsets"] == [0.0] * 4 + [0.0625, 0.125, 0.1875, 0.25] + [0.0] * 4
    original = describe_protocol()
    for name in (
        "training_rows",
        "training_updates",
        "label_delay",
        "body_seconds",
        "process_rss_bytes",
    ):
        assert report[name] == original[name]
    assert "public pixels and arrived labels" in report["phase_information"]
    assert "brightness_offsets" not in original


def test_should_forward_the_gradual_condition_to_the_existing_runner(monkeypatch, capsys):
    calls = []

    def run_demo(**options):
        calls.append(options)
        return {"status": "complete"}

    monkeypatch.setattr(sensor_drift_demo, "run_demo", run_demo)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    assert main(["--gradual-brightness"]) == 0
    assert calls == [{"gradual_brightness": True}]
    assert json.loads(capsys.readouterr().out) == {"status": "complete"}


def test_should_refuse_gradual_replay_without_an_exposure_contract():
    with pytest.raises(ValueError, match="no fixed exposure contract"):
        describe_protocol(gradual_brightness=True, replay=True)
    with pytest.raises(SystemExit):
        main(["--describe", "--gradual-brightness", "--replay"])
