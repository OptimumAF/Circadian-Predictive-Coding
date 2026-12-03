"""Matched wiring of each native family into delayed actuator replay."""

import json

import pytest

from scripts.run_line_dynamics_demo import main
from src.adapters import line_actuator_adaptation as demo
from src.adapters import line_actuator_cpc as native
from src.core.learner_ports import TrainingUpdateFailed


def test_should_describe_matched_native_setup_without_creating_models(capsys, monkeypatch):
    monkeypatch.setattr(
        native, "make_native_models", lambda: pytest.fail("describe created a model")
    )
    assert main(["--actuator-cpc", "--describe"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["methods"] == list(native.FAMILIES)
    assert record["native_configuration"]["architecture"] == [1, 4, 1]
    assert record["native_configuration"]["active_gate"]["min_plasticity"] < 1.0
    with pytest.raises(SystemExit):
        main(["--actuator-cpc", "--actuator-replay", "--describe"])


def test_should_run_native_arms_with_identical_rows_and_read_only_development(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(demo, "PHASE_UPDATES", 1)
    output = tmp_path / "native.json"
    assert main(["--actuator-cpc", "--output", str(output)]) == 0
    result = json.loads(output.read_bytes())
    assert result["status"] == "complete", result["reason"]
    assert len({r["parameters_sha256"] for r in result["initial_native_states"].values()}) == 1
    assert result["work"]["train_forecasts_returned"] == 4 * 4
    assert result["work"]["calibration_steps_returned"] == 0
    for arm in result["arms"].values():
        assert arm == dict(
            updates_attempted=4, updates_returned=4, exposures_returned=8, replay_rows=3
        )
    gates = []
    for index, phase in enumerate(result["phases"], start=1):
        [row] = phase["train"]
        assert row["label_tick"] == row["feature_tick"] + 1
        assert {receipt["second_row_tick"] for receipt in row["updates"].values()} == {
            max(0, index - 2)
        }
        assert (
            row["updates"]["bp"]["native_training"]["work"]["gradient_evaluations_completed"] == 1
        )
        for method in ("pc", "neutral-cpc", "active-cpc"):
            assert row["updates"][method]["native_training"]["work"]["inference_returns"] == 1
        states = phase["native_states"]
        assert states["pc"]["parameters_sha256"] == states["neutral-cpc"]["parameters_sha256"]
        assert states["pc"]["wake"] is None
        assert states["neutral-cpc"]["wake"]["gates"] == [1.0] * 4
        wake = states["active-cpc"]["wake"]
        assert wake["updates"] == index
        gates.append(wake["gates"])
        assert all(state["training_examples"] == 2 * index for state in states.values())
        assert all(len(by_cue) == 2 for by_cue in phase["development"].values())
    assert min(gates[-1]) < 1.0 and gates[0] != gates[-1]


def test_should_preserve_native_attempt_and_previous_arm_receipt_on_failure(monkeypatch):
    original = native.NativeActuatorResidual.update
    calls = 0

    def fail_second(self, rows):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise TrainingUpdateFailed(
                "injected native refusal", "fixture", {"gradient_attempts": 1}
            )
        return original(self, rows)

    monkeypatch.setattr(native.NativeActuatorResidual, "update", fail_second)
    result = demo.run_demo(native=True)
    assert result["status"] == "incomplete" and "injected native refusal" in result["reason"]
    assert result["arms"]["bp"]["updates_returned"] == 1
    row = result["phases"][0]["train"][0]
    assert row["updates"]["pc"]["returned"] is False
    assert row["updates"]["pc"]["native_failure"]["work"] == {"gradient_attempts": 1}
    assert not result["phases"][0]["development"]
