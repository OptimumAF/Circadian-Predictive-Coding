"""Compare two fixed CPU predictors on the existing real line environment."""

from collections.abc import Callable
from math import dist
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any, Protocol

from src.core.line_navigation import LineNavigation
from src.core.line_planning import GOAL_TOLERANCE, HORIZON, choose_line_plan

if TYPE_CHECKING:
    from src.core.line_dynamics import Observation, Transition


TRAIN_GOALS = (-2, 2)
TRAIN_STARTS = (-1, 0, 1)
ROLLOUTS = ((-2, 1, (1, 1, 1)), (2, -1, (0, 0, 0)))
COUNTERFACTUAL = (0, 1)
METHODS = ("action_conditioned", "action_blind")
CONTROL_CASES = ((-2, 1), (2, -1), (-1, 1), (1, -1))
CONTROL_STEP_LIMIT = 6


def describe(*, closed_loop: bool = False) -> dict[str, Any]:
    if type(closed_loop) is not bool:
        raise ValueError("closed_loop must be an exact boolean")
    protocol: dict[str, Any] = dict(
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
    if closed_loop:
        protocol.pop("development_rollouts")
        protocol.pop("counterfactual_state")
        protocol.update(
            protocol_id="line_navigation_receding_horizon_v1",
            development_cases=CONTROL_CASES,
            max_real_steps_per_episode=CONTROL_STEP_LIMIT,
            imagined_horizon=HORIZON,
            planning_rule="minimize final public goal distance, then shorter plan, then action order",
            merit="actual success, return, path, one-step forecast error and false imagined progress",
        )
    return protocol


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
    model: "LinePredictor", state: "Observation", action: int, work: dict[str, int]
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


class LinePredictor(Protocol):
    def predict(self, state: "Observation", action: int) -> "Observation": ...


def run_control_episode(
    model: LinePredictor,
    env: LineNavigation,
    work: dict[str, int],
    record: dict[str, Any],
    *,
    imagined_actions: Callable[["Observation"], tuple[int, ...]] | None = None,
) -> None:
    record.update(success=False, episode_return=0.0, termination="incomplete", steps=[])
    for tick in range(CONTROL_STEP_LIMIT):
        before = env.observation
        row: dict[str, Any] = dict(tick=tick, before=before)
        record["steps"].append(row)
        attempts_before = work["forecasts_attempted"]
        refused_before = work["imagined_nodes_refused"]
        started = perf_counter_ns()
        try:
            plan = choose_line_plan(
                before,
                env.legal_actions,
                lambda state, a: _forecast(model, state, a, work),
                work,
                **({"imagined_actions": imagined_actions} if imagined_actions is not None else {}),
            )
        finally:
            row.update(
                planning_ns=perf_counter_ns() - started,
                imagined_attempts=work["forecasts_attempted"] - attempts_before,
                imagined_refused=work["imagined_nodes_refused"] - refused_before,
            )
        if plan is None:
            record["termination"] = "no_valid_plan"
            return
        action = plan.actions[0]
        first = plan.states[1]
        row.update(imagined_actions=plan.actions, imagined_states=plan.states, action=action)
        step = _step(env, action, "development", work)
        before_distance = abs(before[0] - before[1])
        predicted_progress = before_distance - abs(first[0] - before[1])
        observed_progress = before_distance - abs(step.observation[0] - before[1])
        row.update(
            observed=step.observation,
            terminal=step.terminal,
            one_step_error=dist(first, step.observation),
            predicted_progress=predicted_progress,
            observed_progress=observed_progress,
            false_imagined_goal=abs(first[0] - before[1]) <= GOAL_TOLERANCE and not step.terminal,
            false_imagined_progress=predicted_progress > GOAL_TOLERANCE
            and observed_progress <= GOAL_TOLERANCE,
        )
        record["episode_return"] += step.reward
        if step.terminal:
            record.update(success=True, termination="goal")
            return
    record["termination"] = "real_step_limit"


def _control_comparison(models, work, report) -> None:
    for name, model in models.items():
        trials: list[dict[str, Any]] = []
        report["control_trials"][name] = trials
        for start, goal in CONTROL_CASES:
            trial: dict[str, Any] = dict(start=start, goal=goal, role="development")
            trials.append(trial)
            run_control_episode(model, _construct(start, goal, work), work, trial)
        real_steps = [step for trial in trials for step in trial["steps"] if "observed" in step]
        report["control_summary"][name] = dict(
            completed_episodes=len(trials),
            successes=sum(t["success"] for t in trials),
            return_total=sum(t["episode_return"] for t in trials),
            actual_steps=len(real_steps),
            false_imagined_progress=sum(row["false_imagined_progress"] for row in real_steps),
            false_imagined_goal=sum(row["false_imagined_goal"] for row in real_steps),
            imagined_attempts=sum(step["imagined_attempts"] for t in trials for step in t["steps"]),
            mean_selected_one_step_error=(
                sum(row["one_step_error"] for row in real_steps) / len(real_steps)
                if real_steps
                else None
            ),
        )


def collect_line_training(work: dict[str, int]) -> tuple["Transition", ...]:
    """Read the fixed TRAIN grid through real environment transitions."""
    rows: list["Transition"] = []
    for goal in TRAIN_GOALS:
        for start in TRAIN_STARTS:
            for action in (0, 1):
                environment = _construct(start, goal, work)
                before = environment.observation
                step = _step(environment, action, "train", work)
                rows.append((before, action, step.observation))
    return tuple(rows)


def run_demo(*, closed_loop: bool = False) -> dict[str, Any]:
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
        protocol=describe(closed_loop=closed_loop),
        status="incomplete",
        reason=None,
        work=work,
        development_rollouts=[],
        counterfactual=[],
        summary=None,
    )
    if closed_loop:
        work["imagined_nodes_refused"] = 0
        report.pop("development_rollouts")
        report.pop("counterfactual")
        report.pop("summary")
        report.update(control_trials={}, control_summary={})
    try:
        training = collect_line_training(work)
        models = {}
        for name in METHODS:
            work["fit_attempts"] += 1
            work["fit_rows_attempted"] += len(training)
            models[name] = fit_line_dynamics(training, conditioned=name == METHODS[0])
            work["fit_rows_returned"] += len(training)
            work["fits_returned"] += 1
        if closed_loop:
            _control_comparison(models, work, report)
            report["status"] = "complete"
            return report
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
