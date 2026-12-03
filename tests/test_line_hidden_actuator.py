"""Scripted native ports over the physical hidden-actuator environment."""

import json

import pytest

from scripts.run_line_dynamics_demo import main
from src.adapters import line_hidden_actuator as example


class ScriptedGain:
    def __init__(self, fail=False):
        self.last_training = None
        self.gain = 1.0
        self.inputs = []
        self.fail = fail

    def strength(self, cue):
        assert cue == example.FIXED_FEATURE
        return self.gain

    def update(self, rows):
        assert rows[0] is rows[1]
        target = rows[0]
        assert target.cue == example.FIXED_FEATURE
        self.inputs.append((target.feature_tick, target.signed_effect))
        if self.fail:
            raise ValueError("injected update failure")
        self.gain = target.signed_effect

    def read_state(self):
        return {"updates": len(self.inputs)}


@pytest.fixture
def install_models(monkeypatch):
    def setup(*, fail=False):
        models = {name: ScriptedGain(fail and name == "pc") for name in example.FAMILIES}
        monkeypatch.setattr(example, "make_native_models", lambda: models)

        def verify(states, expected):
            assert all(state["updates"] == expected for state in states.values())

        monkeypatch.setattr(example, "verify_matched_native_states", verify)
        monkeypatch.setattr(example, "ARRIVALS", 2)
        return models

    return setup


def test_does_not_bind_hidden_phase_into_native_inputs_or_use_development_feedback(install_models):
    models = install_models()
    report = example.run_demo()
    assert report["status"] == "complete", report["reason"]
    assert report["work"]["train_steps_returned"] == 6
    assert report["work"]["rule_assignments"] == 6
    assert report["work"]["native_gain_returned"] == 1 + 4 * 3 * 3
    assert all(
        model.inputs == [(0, 1.0), (1, 1.0), (2, -1.0), (3, -1.0), (4, 1.0), (5, 1.0)]
        for model in models.values()
    )
    assert [phase["summary"]["frozen"]["after_all_labels"] for phase in report["phases"]] == [
        2,
        0,
        2,
    ]
    assert [
        phase["summary"]["last_arrived_gain"]["first_both_goals_arrival"]
        for phase in report["phases"]
    ] == [0, 1, 1]
    for phase in report["phases"]:
        assert [point["arrivals"] for point in phase["points"]] == [0, 1, 2]
        assert all(row["label_tick"] == row["feature_tick"] + 1 for row in phase["train"])
        for point in phase["points"]:
            assert all(
                [trial["goal"] for trial in arm["trials"]] == [-1, 1]
                for arm in point["arms"].values()
            )


def test_keeps_paid_prefix_on_failed_native_update(install_models):
    models = install_models(fail=True)
    report = example.run_demo()
    assert report["status"] == "incomplete"
    assert report["reason"] == "ValueError: injected update failure"
    initial = report["phases"][0]
    assert len(initial["points"]) == len(initial["train"]) == 1
    assert initial["train"][0]["updates"]["bp"]["returned"] is True
    assert initial["train"][0]["updates"]["pc"]["returned"] is False
    assert report["native_arms"]["pc"]["updates_attempted"] == 1
    assert report["native_arms"]["pc"]["updates_returned"] == 0
    assert not models["active-cpc"].inputs
    assert len(report["phases"]) == 1


def test_cli_describes_without_constructing_models(monkeypatch, capsys):
    monkeypatch.setattr(example, "make_native_models", lambda: pytest.fail("unexpected model work"))
    assert main(["--hidden-actuator", "--describe"]) == 0
    protocol = json.loads(capsys.readouterr().out)
    assert not protocol["learner_receives_physical_phase"]
    assert protocol["development_arrival_counts"] == list(range(9))
    assert protocol["physical_phases"] == [0, 1, 0]
    assert not protocol["final_evaluation"]
