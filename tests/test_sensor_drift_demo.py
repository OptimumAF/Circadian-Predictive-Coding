"""Resource-free recipe/CLI checks; the one native qualification is recorded separately."""

import json
from typing import Any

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


def test_should_describe_the_fixed_low_data_dose_without_changing_full_inversion(capsys):
    assert main(["--describe", "--low-data-inversion"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["protocol"] == "sensor_low_data_inversion_prearrival_bp_v1"
    assert report["batch_rows"] == [4] * 4 + [1] * 4 + [4] * 4
    assert report["shifted_labels"] == [0, 1, 0, 1]
    assert "rows_per_batch" not in report
    assert report["training_rows"] == report["diagnostic_forward_rows"] == 36
    assert report["training_evaluated_rows"] == 72
    assert report["training_forward_backward_evaluations"] == 24
    assert report["final_evaluation"] is report["comparison"] is False
    full = describe_protocol(contrast_inversion=True)
    assert full["rows_per_batch"] == 4 and full["training_rows"] == 48
    for key in ("label_delay", "seed", "learning_rate", "training_updates", "process_rss_bytes"):
        assert report[key] == full[key]
    assert "public pixels and arrived labels" in report["phase_information"]


@pytest.mark.parametrize(
    "control", ["monitoring", "scheduled", "replay", "learnability", "heldout"]
)
def test_should_refuse_unqualified_assays_on_low_data_inversion(control):
    options: dict[str, Any] = {control: True}
    with pytest.raises(ValueError, match="ordinary TRAIN-only BP"):
        sensor_drift_demo.run_demo(low_data_inversion=True, **options)
    with pytest.raises(SystemExit):
        main(["--describe", "--low-data-inversion", f"--{control}"])


def test_should_dispatch_only_the_ordinary_bp_qualification(monkeypatch, capsys):
    with pytest.raises(ValueError, match="ordinary TRAIN-only BP"):
        sensor_drift_demo.run_demo(low_data_inversion=True, method="pc")
    with pytest.raises(SystemExit):
        main(["--describe", "--low-data-inversion", "--method", "pc"])
    calls = []

    def run_demo(**options):
        calls.append(options)
        return {"status": "complete"}

    monkeypatch.setattr(sensor_drift_demo, "run_demo", run_demo)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    assert main(["--low-data-inversion"]) == 0
    assert calls == [{"low_data_inversion": True}]
    assert json.loads(capsys.readouterr().out) == {"status": "complete"}


def test_should_describe_three_context_schedule_with_original_delay_and_no_final(capsys):
    assert main(["--describe", "--three-context"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["phases"] == ["A", "brightness_plus_0.25", "contrast_inversion", "A_return"]
    assert report["label_delay"] == 2
    assert report["training_updates"] == report["diagnostic_forward_calls"] == 16
    assert report["training_rows"] == report["diagnostic_forward_rows"] == 64
    assert report["final_evaluation"] is report["comparison"] is False
    assert describe_protocol()["training_updates"] == 12


@pytest.mark.parametrize("flag", ["--scheduled", "--replay", "--heldout", "--learnability"])
def test_should_refuse_options_without_a_three_context_protocol(flag, tmp_path):
    output = tmp_path / "never-created.json"
    with pytest.raises(SystemExit):
        main(["--three-context", flag, "--output", str(output)])
    assert not output.exists()


def test_should_pass_three_context_intent_to_the_existing_runner(monkeypatch, capsys):
    calls: list[dict[str, Any]] = []

    def run_demo(**options):
        calls.append(options)
        return dict(status="complete")

    with pytest.raises(ValueError, match="ordinary TRAIN-only method"):
        sensor_drift_demo.run_demo(three_context=True, method="pc", monitoring=True, heldout=True)
    monkeypatch.setattr(sensor_drift_demo, "run_demo", run_demo)
    assert main(["--three-context"]) == 0
    assert calls == [{"three_context": True}]
    assert json.loads(capsys.readouterr().out) == {"status": "complete"}


def test_should_describe_three_context_monitoring_without_changing_the_learning_protocol(capsys):
    assert main(["--describe", "--three-context", "--monitoring"]) == 0
    report = json.loads(capsys.readouterr().out)
    monitor = report.pop("monitoring")
    assert report.pop("protocol") == "sensor_three_context_prearrival_monitoring_bp_v1"
    baseline = describe_protocol(three_context=True)
    baseline.pop("protocol")
    assert report == baseline
    assert monitor["phase_schedule"] == [phase for phase in report["phases"] for _ in range(4)]
    assert monitor["feedback"] is False
