"""Exercise recurring actuator ownership, delayed labels and matched replay."""

import json

import pytest

from scripts.run_line_dynamics_demo import main
from src.adapters import line_actuator_adaptation as demo


def test_should_reverse_only_the_actual_command_mapping_and_report_legal_edges():
    env = demo.ActuatorLine(-2, 1, 1)
    assert env.legal_actions == (0,)
    before = env.observation
    for invalid in (1, False, -1):
        with pytest.raises(ValueError, match="legal"):
            env.step(invalid)
        assert env.observation == before
    assert env.step(0).observation == (-0.5, 0.5)
    assert env.legal_actions == (0, 1)
    for cue, action in ((0, 1), (1, 0)):
        other = demo.ActuatorLine(0, 1, cue)
        assert other.step(action).terminal and other.observation == (0.5, 0.5)


def test_should_fit_only_arrived_rows_and_match_exposure_within_each_phase(monkeypatch, tmp_path):
    monkeypatch.setattr(demo, "PHASE_UPDATES", 1)
    output = tmp_path / "actuator.json"
    assert main(["--actuator-replay", "--output", str(output)]) == 0
    report = json.loads(output.read_bytes())
    assert report["status"] == "complete"
    assert report["work"]["train_steps_returned"] == 4
    assert report["work"]["train_forecasts_returned"] == 4 * 3
    assert report["work"]["calibration_steps_returned"] == 2
    assert report["work"]["validation_forecasts_returned"] == 4 * 3 * 2 * 2
    expected = dict(updates_attempted=4, updates_returned=4, exposures_returned=8, replay_rows=0)
    assert report["arms"]["frozen"]["updates_attempted"] == 0
    assert report["arms"]["current_twice"] == expected
    assert report["arms"]["opposite_cue_replay"] == dict(expected, replay_rows=3)
    assert report["replay_peak_entries"] == 2
    assert report["protocol"]["train_goal"] not in report["protocol"]["development_goals"]
    for index, phase in enumerate(report["phases"]):
        assert phase["cue"] == index % 2
        [row] = phase["train"]
        assert row["observed_gain"] == (1 if index % 2 == 0 else -1)
        assert row["feature_tick"] == index and row["label_tick"] == index + 1
        for name, update in row["updates"].items():
            replayed = index > 0 and name == "opposite_cue_replay"
            assert update["returned"] and update["replayed"] == replayed
            assert update["second_row_tick"] == (index - 1 if replayed else index)
        assert phase["weights"]["frozen"] == report["calibration"]["initial"]
        for readouts in phase["development"].values():
            for readout in readouts.values():
                assert 0 <= readout["directions_correct"] <= 2
                assert 0 <= readout["goals_reached"] <= 2
                assert {trial["goal"] for trial in readout["trials"]} == {-1, 1}


def test_should_keep_first_paid_update_when_second_residual_fails(monkeypatch, tmp_path):
    original = demo.ActuatorResidual.update
    calls = []

    def fail_second(self, rows):
        calls.append(rows)
        if len(calls) == 2:
            raise RuntimeError("injected residual failure")
        return original(self, rows)

    monkeypatch.setattr(demo.ActuatorResidual, "update", fail_second)
    output = tmp_path / "failed.json"
    assert main(["--actuator-replay", "--output", str(output)]) == 1
    report = json.loads(output.read_bytes())
    assert report["status"] == "incomplete" and "injected" in report["reason"]
    assert report["arms"]["current_twice"]["exposures_returned"] == 2
    assert report["arms"]["opposite_cue_replay"]["updates_attempted"] == 1
    assert report["arms"]["opposite_cue_replay"]["exposures_returned"] == 0
    assert report["work"]["train_steps_returned"] == 1
    assert report["work"]["development_steps_attempted"] == 0
    [phase] = report["phases"]
    assert phase["train"][0]["label_tick"] == 1
    assert phase["train"][0]["updates"]["opposite_cue_replay"]["returned"] is False
