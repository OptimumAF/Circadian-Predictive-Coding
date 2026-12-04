"""Compare two fixed CPU predictors on the existing real line environment."""

from math import dist
from typing import TYPE_CHECKING, Any

from src.core.line_navigation import LineNavigation

if TYPE_CHECKING:
    from src.core.line_dynamics import AffineLineDynamics, Observation, Transition


TRAIN_GOALS = (-2, 2)
TRAIN_STARTS = (-1, 0, 1)
ROLLOUTS = ((-2, 1, (1, 1, 1)), (2, -1, (0, 0, 0)))
COUNTERFACTUAL = (0, 1)
METHODS = ("action_conditioned", "action_blind")


def describe() -> dict[str, Any]:
    return dict(
        protocol_id="line_navigation_affine_dynamics_v1",
        public_representation=["position / 2", "goal / 2"],
        train_goals=TRAIN_GOALS,
        train_starts=TRAIN_STARTS,
        train_rows=12,
        development_rollouts=ROLLOUTS,
        counterfactual_state=COUNTERFACTUAL,
        methods=METHODS,
        merit="one-step and recursive coordinate error against actual returns",
        final_evaluation=False,
    )


def _construct(start: int, goal: int, work: dict[str, int]) -> LineNavigation:
    work["environment_attempts"] += 1
    environment = LineNavigation(start, goal)
    work["environments_returned"] += 1
    return environment


def _step(environment: LineNavigation, action: int, role: str, work: dict[str, int]):
    if action not in environment.legal_actions:
        raise ValueError("fixed trajectory requested an illegal action")
    work[role + "_steps_attempted"] += 1
    result = environment.step(action)
    work[role + "_steps_returned"] += 1
    return result


def _forecast(
    model: "AffineLineDynamics", state: "Observation", action: int, work: dict[str, int]
) -> "Observation":
    work["forecasts_attempted"] += 1
    result = model.predict(state, action)
    work["forecasts_returned"] += 1
    return result


def _rollout(start, goal, actions, models, work, evidence) -> None:
    environment = _construct(start, goal, work)
    forecast_states = dict.fromkeys(METHODS, environment.observation)
    for index, action in enumerate(actions):
        before = environment.observation
        truth = _step(environment, action, "development", work)
        row = dict(
            before=before,
            action=action,
            observed=truth.observation,
            terminal=truth.terminal,
            predictions={},
        )
        evidence.append(row)
        for name, model in models.items():
            forecasts: dict[str, Any] = {}
            row["predictions"][name] = forecasts
            forecasts["one_step"] = _forecast(model, before, action, work)
            recursive = _forecast(model, forecast_states[name], action, work)
            forecasts["open_loop"] = recursive
            forecast_states[name] = recursive
            forecasts["one_step_error"] = dist(forecasts["one_step"], truth.observation)
            forecasts["open_loop_error"] = dist(recursive, truth.observation)
        if truth.terminal != (index == len(actions) - 1):
            raise ValueError("real development rollout ended at an unexpected step")


def _counterfactual(models, work, evidence) -> dict[str, float]:
    for action in (0, 1):
        environment = _construct(*COUNTERFACTUAL, work)
        before = environment.observation
        truth = _step(environment, action, "development", work)
        row = dict(before=before, action=action, observed=truth.observation, predictions={})
        evidence.append(row)
        for name, model in models.items():
            row["predictions"][name] = _forecast(model, before, action, work)
    return dict(real=dist(evidence[0]["observed"], evidence[1]["observed"])) | {
        name: dist(evidence[0]["predictions"][name], evidence[1]["predictions"][name])
        for name in models
    }


def run_demo() -> dict[str, Any]:
    from src.core.line_dynamics import fit_line_dynamics

    work = dict.fromkeys(
        (
            "environment_attempts",
            "environments_returned",
            "train_steps_attempted",
            "train_steps_returned",
            "development_steps_attempted",
            "development_steps_returned",
            "fit_attempts",
            "fits_returned",
            "fit_rows_attempted",
            "fit_rows_returned",
            "forecasts_attempted",
            "forecasts_returned",
        ),
        0,
    )
    report: dict[str, Any] = dict(
        protocol=describe(),
        status="incomplete",
        reason=None,
        work=work,
        development_rollouts=[],
        counterfactual=[],
        summary=None,
    )
    rows: list["Transition"] = []
    try:
        for goal in TRAIN_GOALS:
            for start in TRAIN_STARTS:
                for action in (0, 1):
                    environment = _construct(start, goal, work)
                    before = environment.observation
                    step = _step(environment, action, "train", work)
                    rows.append((before, action, step.observation))
        training = tuple(rows)
        models = {}
        for name in METHODS:
            work["fit_attempts"] += 1
            work["fit_rows_attempted"] += len(training)
            models[name] = fit_line_dynamics(training, conditioned=name == METHODS[0])
            work["fit_rows_returned"] += len(training)
            work["fits_returned"] += 1
        for start, goal, actions in ROLLOUTS:
            trace: list[Any] = []
            report["development_rollouts"].append(
                dict(start=start, goal=goal, role="development", steps=trace)
            )
            _rollout(start, goal, actions, models, work, trace)
        spread = _counterfactual(models, work, report["counterfactual"])
        rows_by_method = {
            name: [
                step["predictions"][name]
                for trial in report["development_rollouts"]
                for step in trial["steps"]
            ]
            for name in METHODS
        }
        report["summary"] = {
            name: dict(
                mean_one_step_error=sum(row["one_step_error"] for row in predictions)
                / len(predictions),
                max_open_loop_error=max(row["open_loop_error"] for row in predictions),
                mean_open_loop_error=sum(row["open_loop_error"] for row in predictions)
                / len(predictions),
                counterfactual_separation=spread[name],
            )
            for name, predictions in rows_by_method.items()
        }
        report["observed_counterfactual_separation"] = spread["real"]
        report["status"] = "complete"
    except (RuntimeError, ValueError, FloatingPointError) as error:
        report["reason"] = f"{type(error).__name__}: {error}"
    return report
