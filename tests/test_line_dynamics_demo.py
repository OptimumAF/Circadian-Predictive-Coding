"""Shape, causal development and paid-prefix checks without the demo fit."""

import json

import pytest

from scripts.run_line_dynamics_demo import main
from src.adapters import line_dynamics_demo as demo
from src.core import line_dynamics


LITERAL = (
    ((0.0, 0.0), 0, (-0.25, 0.0)),
    ((0.0, 0.0), 1, (0.25, 0.0)),
    ((0.25, 0.0), 0, (0.0, 0.0)),
    ((0.0, 0.25), 0, (-0.25, 0.25)),
    ((0.25, 0.25), 1, (0.5, 0.25)),
)


def test_should_fit_distinct_action_effects_and_reuse_the_action_blind_design():
    active = line_dynamics.fit_line_dynamics(LITERAL, conditioned=True)
    blind = line_dynamics.fit_line_dynamics(LITERAL, conditioned=False)
    state = (0.125, 0.125)
    assert active.predict(state, 0) == pytest.approx((-0.125, 0.125))
    assert active.predict(state, 1) == pytest.approx((0.375, 0.125))
    assert blind.predict(state, 0) == blind.predict(state, 1)
    assert not active._coefficients.flags.writeable


@pytest.mark.parametrize(
    "bad_rows",
    [
        (),
        LITERAL * 13,
        LITERAL[:1],
        (([0.0, 0.0], 0, (0.0, 0.0)),),
        (((0.0, 0.0), True, (0.0, 0.0)),),
        (((0.0, 0.0), 0, (float("nan"), 0.0)),),
        (((10**400, 0.0), 0, (0.0, 0.0)),),
    ],
)
def test_should_refuse_invalid_or_rank_deficient_training(bad_rows):
    with pytest.raises(ValueError):
        line_dynamics.fit_line_dynamics(bad_rows, conditioned=True)


class ScriptedLineModel:
    def __init__(self, conditioned, fail=False):
        self.conditioned = conditioned
        self.calls = 0
        self.fail = fail

    def predict(self, before, action):
        self.calls += 1
        if self.fail and self.calls == 2:
            raise RuntimeError("injected second forecast failure")
        position, goal = before
        return (position + (0.5 if action else -0.5) if self.conditioned else position, goal)


def install_scripted(monkeypatch, *, fail=False):
    fits = []

    def fit(rows, *, conditioned):
        fits.append((rows, conditioned))
        return ScriptedLineModel(conditioned, fail)

    monkeypatch.setattr(line_dynamics, "fit_line_dynamics", fit)
    return fits


def test_should_run_real_development_sequences_after_fixed_train_with_recursive_inputs(
    monkeypatch, tmp_path, capsys
):
    fits = install_scripted(monkeypatch)
    path = tmp_path / "line.json"
    assert main(["--output", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "complete"
    report = json.loads(path.read_bytes())
    assert [conditioned for _, conditioned in fits] == [True, False]
    assert fits[0][0] is fits[1][0] and len(fits[0][0]) == 12
    assert {before[1] for before, _, _ in fits[0][0]} == {-1.0, 1.0}
    assert {run["goal"] for run in report["development_rollouts"]} == {-1, 1}
    assert all(len(run["steps"]) == 3 for run in report["development_rollouts"])
    right = report["development_rollouts"][0]["steps"]
    assert [r["predictions"]["action_blind"]["open_loop"][0] for r in right] == [-1.0] * 3
    assert [r["predictions"]["action_blind"]["one_step"][0] for r in right] == [-1.0, -0.5, 0.0]
    assert all(left["before"] == [0.0, 0.5] for left in report["counterfactual"])
    assert report["observed_counterfactual_separation"] == 1.0
    assert report["summary"]["action_conditioned"]["max_open_loop_error"] == 0.0
    assert report["summary"]["action_blind"]["counterfactual_separation"] == 0.0
    assert report["work"]["train_steps_returned"] == 12
    assert report["work"]["development_steps_returned"] == 8
    assert report["work"]["fits_returned"] == 2 and report["work"]["fit_rows_returned"] == 24
    assert report["work"]["forecasts_returned"] == 28
    original = path.read_bytes()
    with pytest.raises(SystemExit, match="2"):
        main(["--output", str(path)])
    assert path.read_bytes() == original and len(fits) == 2


def test_should_publish_a_paid_prefix_when_the_second_model_forecast_fails(monkeypatch, tmp_path):
    install_scripted(monkeypatch, fail=True)
    path = tmp_path / "failed.json"
    assert main(["--output", str(path)]) == 1
    report = json.loads(path.read_bytes())
    assert report["status"] == "incomplete" and "injected" in report["reason"]
    assert report["summary"] is None
    assert report["development_rollouts"][0]["steps"][0]["observed"] == [-0.5, 0.5]
    assert report["work"]["development_steps_returned"] == report["work"]["forecasts_returned"] == 1
    assert report["work"]["forecasts_attempted"] == 2
    assert report["counterfactual"] == []


def test_should_describe_without_constructing_environments_or_models(monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("description performed environment or fitting work")

    monkeypatch.setattr(demo, "LineNavigation", unexpected)
    monkeypatch.setattr(line_dynamics, "fit_line_dynamics", unexpected)
    assert main(["--describe"]) == 0
    assert json.loads(capsys.readouterr().out)["final_evaluation"] is False


def test_should_apply_only_the_first_imagined_action_then_replan(monkeypatch, tmp_path):
    fits = install_scripted(monkeypatch)
    path = tmp_path / "control.json"
    assert main(["--closed-loop", "--output", str(path)]) == 0
    report = json.loads(path.read_bytes())
    assert report["status"] == "complete"
    assert fits[0][0] is fits[1][0] and len(fits[0][0]) == 12
    assert report["protocol"]["imagined_horizon"] == 2
    assert report["control_summary"]["action_conditioned"]["successes"] == 4
    assert report["control_summary"]["action_conditioned"]["mean_selected_one_step_error"] == 0
    assert report["control_summary"]["action_blind"]["successes"] < 4
    for method, trials in report["control_trials"].items():
        n = len(trials)
        assert n == report["control_summary"][method]["completed_episodes"] == 4
        assert {trial["goal"] for trial in trials} == {-1, 1}
        for trial in trials:
            steps = trial["steps"]
            assert len(steps) <= 6
            for past, following in zip(steps, steps[1:]):
                assert past["observed"] == following["before"]
            for step in steps:
                assert step["imagined_actions"][0] == step["action"]
                assert len(step["imagined_actions"]) <= 2
    totals = [r["imagined_attempts"] for r in report["control_summary"].values()]
    assert sum(totals) == report["work"]["forecasts_attempted"]
    assert report["work"]["forecasts_returned"] > report["work"]["development_steps_returned"]


def test_should_record_physical_failure_when_the_model_predicts_an_impossible_goal(monkeypatch):
    class Optimistic:
        def predict(self, before, action):
            return (before[1], before[1])

    monkeypatch.setattr(line_dynamics, "fit_line_dynamics", lambda *a, **k: Optimistic())
    report = demo.run_demo(closed_loop=True)
    assert report["status"] == "complete"
    trial = report["control_trials"]["action_conditioned"][2]
    assert trial["start"] == -1 and trial["goal"] == 1
    first = trial["steps"][0]
    assert first["imagined_states"][1] == (0.5, 0.5)
    assert first["observed"] == (-1.0, 0.5)
    assert first["false_imagined_goal"] and first["false_imagined_progress"]
    assert first["one_step_error"] == 1.5
    assert not trial["success"] and trial["termination"] == "real_step_limit"


def test_should_account_for_all_pruned_invalid_predictions(monkeypatch):
    class Invalid:
        def predict(self, before, action):
            return (2.0, before[1])

    monkeypatch.setattr(line_dynamics, "fit_line_dynamics", lambda *a, **k: Invalid())
    report = demo.run_demo(closed_loop=True)
    assert report["status"] == "complete"
    assert report["work"]["forecasts_returned"] == report["work"]["imagined_nodes_refused"] == 12
    assert report["work"]["development_steps_attempted"] == 0
    for trials in report["control_trials"].values():
        assert all(not t["success"] and t["termination"] == "no_valid_plan" for t in trials)
