"""Software-only native banks over real delayed LineNavigation transitions."""

import json

import pytest

from scripts.run_line_dynamics_demo import main
from src.adapters import line_routed_actuator as demo


class ScriptedModel:
    def __init__(self):
        self.gain = 1.0
        self.steps = []
        self.last_training = None
        self.callback = lambda: None

    def read_state(self):
        return {"steps": tuple(self.steps), "gain": self.gain}

    def strength(self, cue):
        assert cue == 0
        return self.gain

    def update(self, rows):
        assert rows[0] is rows[1] and rows[0].cue == 0
        self.steps.append(rows[0].feature_tick)
        self.gain = rows[0].signed_effect
        self.callback()


@pytest.fixture
def installed(monkeypatch):
    banks = {route: {name: ScriptedModel() for name in demo.FAMILIES} for route in demo.CONTEXTS}
    values = iter(banks.values())
    monkeypatch.setattr(demo, "make_native_models", lambda: next(values))
    monkeypatch.setattr(demo, "ARRIVALS", 2)
    monkeypatch.setattr(demo, "_storage", lambda *_: 123)

    def verify(states, count):
        assert all(len(state["steps"]) == count for state in states.values())

    monkeypatch.setattr(demo, "verify_matched_native_states", verify)
    return banks


def test_route_changes_only_after_delayed_feedback_and_keeps_inactive_owners(installed):
    result = demo.run_demo()
    assert result["status"] == "complete", result["reason"]
    assert result["work"]["route_assignments"] == 6
    assert result["work"]["route_changes"] == 2
    assert result["work"]["inactive_checks"] == 6
    assert result["work"]["train_steps_returned"] == 6
    for phase, expected in zip(result["phases"], ("positive", "negative", "positive"), strict=True):
        assert all(row["label_tick"] == row["feature_tick"] + 1 for row in phase["train"])
        assert all(row["route_after"] == expected for row in phase["train"])
        assert all(row["inactive_owners_unchanged"] for row in phase["train"])
        assert all(point["route"] == expected for point in phase["points"][1:])
    assert [phase["points"][0]["route"] for phase in result["phases"]] == [
        "positive",
        "positive",
        "negative",
    ]
    assert all(model.steps == [0, 1, 4, 5] for model in installed["positive"].values())
    assert all(model.steps == [2, 3] for model in installed["negative"].values())


def test_stops_if_paid_update_changes_an_inactive_owner(installed):
    left = installed["positive"]["bp"]
    right = installed["negative"]["bp"]
    left.callback = lambda: setattr(right, "gain", 0.5)
    report = demo.run_demo()
    assert report["status"] == "incomplete"
    assert "inactive actuator owner changed" in report["reason"]
    assert len(report["phases"]) == 1 and len(report["phases"][0]["points"]) == 1
    assert report["native_arms"]["bp"]["positive"]["updates_returned"] == 1
    assert right.steps == []


def test_preview_describes_inferred_not_supplied_context(monkeypatch, capsys):
    monkeypatch.setattr(demo, "make_native_models", lambda: pytest.fail("preview trained"))
    assert main(["--routed-actuator", "--describe"]) == 0
    protocol = json.loads(capsys.readouterr().out)
    assert protocol["owner_slots"] == ["positive", "negative"]
    assert not protocol["learner_receives_physical_phase"]
    assert "arrived TRAIN" in protocol["route_feedback"]
    with pytest.raises(ValueError):
        demo._route(0.0)
