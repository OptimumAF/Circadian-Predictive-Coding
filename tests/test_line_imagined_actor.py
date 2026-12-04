"""Check the return math and experiment boundaries without repeating the fixed run."""

import json
from typing import Any

import numpy as np
import pytest

from scripts.run_line_dynamics_demo import main
from src.adapters import line_imagined_actor as actor
from src.core.line_navigation import LineStep


def test_truncation_bootstraps_and_terminal_cuts_future_value():
    targets = actor.lambda_returns([0.0, 1.0], [True, False], [2.0, 3.0, 99.0])
    assert targets == pytest.approx([1.33, 1.0])
    targets = actor.lambda_returns([0.0, 1.0], [True, True], [2.0, 3.0, 4.0])
    assert targets == pytest.approx([0.95 * (0.2 * 3 + 0.8 * 4.8), 4.8])
    with pytest.raises(ValueError, match="one extra value"):
        actor.lambda_returns([0.0], [], [0.0])


def test_terminal_training_moves_policy_toward_credited_action_and_freezes():
    learner = actor._ActorCritic()
    before = (0.0, 0.5)
    assert learner.probabilities(before, (1,)) == (0.0, 1.0)
    row = actor._Record(before, 1, (0.5, 0.5), LineStep((0.5, 0.5), 1.0, True))
    learner.update([row])
    assert learner.probabilities(before, (0, 1))[1] > 0.5
    assert learner.critic == pytest.approx([0.075, 0.15])
    learner.freeze()
    assert not learner.actor.flags.writeable
    with pytest.raises(ValueError, match="frozen"):
        learner.update([row])


class OptimisticModel:
    def predict(self, state, action):
        return state[1], state[1]


class InvalidModel:
    def predict(self, state, action):
        return 1.1, state[1]


@pytest.mark.parametrize("model", [OptimisticModel(), InvalidModel()])
def test_false_model_goals_or_invalid_predictions_are_never_real_success(model):
    learner = actor._ActorCritic()
    learner.freeze()
    work = actor._work()
    trial: dict[str, Any] = dict(start=0, goal=1, success=False, episode_return=0.0, steps=[])
    if isinstance(model, InvalidModel):
        with pytest.raises(ValueError, match="state bounds"):
            actor._evaluate(learner, model, trial, work, lambda: None)
        assert work["refused_predictions"] == 1
        assert work["development_steps_attempted"] == 0
    else:
        actor._evaluate(learner, model, trial, work, lambda: None)
        assert trial["steps"][0]["false_goal"] is True
        assert trial["steps"][0]["false_progress"] is True
        assert trial["steps"][0]["actual"]["terminal"] is False
        assert not trial["success"]
    assert trial["episode_return"] == 0.0


def test_imagined_episode_stops_after_terminal_without_physics():
    learner = actor._ActorCritic()
    work = actor._work()
    rows = actor._training_episode(
        learner, np.random.default_rng(1), OptimisticModel(), 0, 2, work, lambda: None
    )
    assert len(rows) == 1 and rows[0].step.terminal
    assert work["forecasts_attempted"] == work["forecasts_returned"] == 1
    assert work["train_steps_attempted"] == work["environment_attempts"] == 0


def test_composition_seals_train_before_development_and_charges_every_attempt(monkeypatch):
    phases = []
    monkeypatch.setattr(actor, "ROUNDS", 1)

    def training(learner, rng, model, start, goal, work, guard):
        assert (start, goal) in actor.STARTS
        assert goal in actor.TRAIN_GOALS
        assert learner.actor.flags.writeable
        phases.append(("imagined" if model is not None else "real", start, goal))
        state = (start / 2, goal / 2)
        return [actor._Record(state, 1, (0.5, 0.5), LineStep(state, 0.0, False))]

    def evaluate(learner, model, trial, work, guard):
        assert not learner.actor.flags.writeable
        assert trial["goal"] not in actor.TRAIN_GOALS
        assert (trial["start"], trial["goal"]) in actor.CONTROL_CASES
        phases.append(("development", trial["start"], trial["goal"]))
        trial["steps"].append(dict(error=0.0, false_goal=False, false_progress=False))

    monkeypatch.setattr(actor, "_training_episode", training)
    monkeypatch.setattr(actor, "_evaluate", evaluate)
    report = actor.run_demo()
    assert report["status"] == "complete"
    assert phases == [
        (name, start, goal) for name in ("imagined", "real") for start, goal in actor.STARTS
    ] + [("development", start, goal) for _ in actor.METHODS for start, goal in actor.CONTROL_CASES]
    assert report["fit_work"]["fit_rows_returned"] == 12
    assert report["train_work"]["imagined"]["updates_returned"] == 6
    assert report["train_work"]["real"]["updates_returned"] == 6
    assert report["train_work"]["frozen"]["updates_returned"] == 0


def test_cli_describes_fixed_protocol_without_running(monkeypatch, capsys):
    def forbidden():
        pytest.fail("description started an experiment")

    monkeypatch.setattr(actor, "run_demo", forbidden)
    assert main(["--imagined-actor", "--describe"]) == 0
    protocol = json.loads(capsys.readouterr().out)
    assert protocol["seed"] == 5481
    assert protocol["max_training_steps_per_arm"] == 288
    assert protocol["max_development_steps_total"] == 72
    assert not protocol["final_evaluation"]
