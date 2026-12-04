"""Train small actor-critics on matched imagined or real LineNavigation paths."""

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from math import dist
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.adapters.line_dynamics_demo import (
    CONTROL_CASES,
    CONTROL_STEP_LIMIT,
    TRAIN_GOALS,
    TRAIN_STARTS,
    LinePredictor,
    _construct,
    _forecast,
    _step,
    collect_line_training,
)
from src.core.line_dynamics import Observation, fit_line_dynamics
from src.core.line_navigation import LineStep
from src.core.line_planning import (
    GOAL_TOLERANCE,
    _legal_imagined_actions,
    _reached,
    _valid_prediction,
)
from src.shared.process_memory import ProcessRssSampler

SEED = 5481
ROUNDS = 16
HORIZON = 3
DISCOUNT = 0.95
TRACE = 0.8
ACTOR_RATE = 0.25
CRITIC_RATE = 0.15
WALL_SECONDS = 30
RSS_BYTES = 256 * 1024**2
METHODS = ("imagined", "real", "frozen")
STARTS = tuple((start, goal) for goal in TRAIN_GOALS for start in TRAIN_STARTS)


def describe() -> dict[str, Any]:
    return dict(
        protocol_id="line_navigation_imagined_actor_critic_v1",
        train_resets=STARTS,
        dynamics_train_rows=12,
        development_resets=CONTROL_CASES,
        final_evaluation=False,
        seed=SEED,
        rounds=ROUNDS,
        horizon=HORIZON,
        max_training_steps_per_arm=ROUNDS * len(STARTS) * HORIZON,
        max_development_steps_per_episode=CONTROL_STEP_LIMIT,
        max_development_steps_total=len(METHODS) * len(CONTROL_CASES) * CONTROL_STEP_LIMIT,
        discount=DISCOUNT,
        trace=TRACE,
        actor_rate=ACTOR_RATE,
        critic_rate=CRITIC_RATE,
        actor_features=("goal_minus_position", "bias"),
        critic_features=("absolute_goal_offset", "bias"),
        models=METHODS,
        policy_training="masked categorical sampling in independently seeded arms",
        development="greedy frozen actor, lower action on ties, one selected forecast per step",
        host_limits=dict(wall_seconds=WALL_SECONDS, sampled_peak_rss_bytes=RSS_BYTES),
        reward_scope="unit goal reward and termination inferred from imagined coordinates",
    )


def lambda_returns(
    rewards: Sequence[float], continuations: Sequence[bool], values: Sequence[float]
) -> NDArray[np.float64]:
    """Use the final critic estimate only when the trajectory may continue."""
    if len(rewards) != len(continuations) or len(values) != len(rewards) + 1:
        raise ValueError("lambda return requires rewards, continuations and one extra value")
    target = values[-1]
    result = []
    for index in reversed(range(len(rewards))):
        target = rewards[index] + DISCOUNT * continuations[index] * (
            (1 - TRACE) * values[index + 1] + TRACE * target
        )
        result.append(target)
    return np.array(result[::-1], dtype=np.float64)


def _actor_features(state: Observation) -> tuple[float, float]:
    return state[1] - state[0], 1.0


def _critic_features(state: Observation) -> tuple[float, float]:
    return abs(state[1] - state[0]), 1.0


@dataclass(frozen=True)
class _Record:
    before: Observation
    action: int
    distribution: tuple[float, float]
    step: LineStep


@dataclass
class _ActorCritic:
    actor: NDArray[np.float64] = field(default_factory=lambda: np.zeros((2, 2), dtype=np.float64))
    critic: NDArray[np.float64] = field(default_factory=lambda: np.zeros(2, dtype=np.float64))

    def probabilities(self, state: Observation, legal: tuple[int, ...]) -> tuple[float, float]:
        if not legal:
            raise ValueError("actor requires a legal action")
        logits = np.asarray(_actor_features(state)) @ self.actor
        allowed = logits[list(legal)]
        choices = np.exp(allowed - max(allowed))
        probabilities = np.zeros(2)
        probabilities[list(legal)] = choices / choices.sum()
        return float(probabilities[0]), float(probabilities[1])

    def update(self, trajectory: list[_Record]) -> None:
        if not self.actor.flags.writeable or not self.critic.flags.writeable:
            raise ValueError("a frozen actor-critic cannot train")
        actor_features = np.array([_actor_features(row.before) for row in trajectory])
        critic_features = np.array([_critic_features(row.before) for row in trajectory])
        values = critic_features @ self.critic
        end_value = float(
            np.asarray(_critic_features(trajectory[-1].step.observation)) @ self.critic
        )
        returns = lambda_returns(
            [row.step.reward for row in trajectory],
            [not row.step.terminal for row in trajectory],
            [*values, end_value],
        )
        advantages = returns - values
        action_errors = -np.array([row.distribution for row in trajectory])
        action_errors[np.arange(len(trajectory)), [row.action for row in trajectory]] += 1
        actor = self.actor + ACTOR_RATE * actor_features.T @ (
            advantages[:, None] * action_errors
        ) / len(trajectory)
        critic = self.critic + CRITIC_RATE * (critic_features.T @ advantages) / len(trajectory)
        if not np.isfinite(actor).all() or not np.isfinite(critic).all():
            raise ValueError("actor-critic update is nonfinite")
        self.actor, self.critic = actor, critic

    def snapshot(self) -> dict[str, Any]:
        return dict(actor=self.actor.tolist(), critic=self.critic.tolist())

    def freeze(self) -> None:
        self.actor.setflags(write=False)
        self.critic.setflags(write=False)


def _imagined_step(model: LinePredictor, state: Observation, action: int, work: dict[str, int]):
    predicted = _forecast(model, state, action, work)
    if not _valid_prediction(predicted, state[1]):
        work["refused_predictions"] += 1
        raise ValueError("imagined transition violates public state bounds")
    reached = _reached(predicted)
    return LineStep(predicted, float(reached), reached)


def _training_episode(
    learner: _ActorCritic,
    rng: np.random.Generator,
    model: LinePredictor | None,
    start: int,
    goal: int,
    work: dict[str, int],
    guard: Callable[[], None],
) -> list[_Record]:
    environment = None if model is not None else _construct(start, goal, work)
    state = start / 2, goal / 2
    trajectory = []
    for _ in range(HORIZON):
        guard()
        legal = _legal_imagined_actions(state) if environment is None else environment.legal_actions
        probabilities = learner.probabilities(state, legal)
        work["actor_calls"] += 1
        action = int(rng.choice(2, p=probabilities))
        if model is not None:
            step = _imagined_step(model, state, action, work)
        else:
            assert environment is not None
            step = _step(environment, action, "train", work)
        trajectory.append(_Record(state, action, probabilities, step))
        state = step.observation
        if step.terminal:
            break
    return trajectory


def _evaluate(
    learner: _ActorCritic | None,
    model: LinePredictor,
    trial: dict[str, Any],
    work: dict[str, int],
    guard: Callable[[], None],
    *,
    fallback_after_error: float | None = None,
) -> None:
    environment = _construct(trial["start"], trial["goal"], work)
    fallback_active = False
    if fallback_after_error is not None:
        trial.update(fallback_trigger_at=None, fallback_steps=0)
    for _ in range(CONTROL_STEP_LIMIT):
        guard()
        before = environment.observation
        legal = environment.legal_actions
        if learner is None or fallback_active:
            toward_goal = int(before[1] > before[0])
            action = toward_goal if toward_goal in legal else legal[0]
            probabilities = float(action == 0), float(action == 1)
            if fallback_active:
                trial["fallback_steps"] += 1
        else:
            probabilities = learner.probabilities(before, legal)
            work["actor_calls"] += 1
            action = max(legal, key=probabilities.__getitem__)
        row: dict[str, Any] = dict(before=before, action=action, probabilities=probabilities)
        trial["steps"].append(row)
        predicted = _imagined_step(model, before, action, work)
        row["predicted"] = asdict(predicted)
        actual = _step(environment, action, "development", work)
        delta = abs(before[0] - before[1])
        predicted_progress = delta - abs(predicted.observation[0] - before[1])
        actual_progress = delta - abs(actual.observation[0] - before[1])
        row.update(
            actual=asdict(actual),
            error=dist(predicted.observation, actual.observation),
            false_goal=predicted.terminal and not actual.terminal,
            false_progress=predicted_progress > GOAL_TOLERANCE
            and actual_progress <= GOAL_TOLERANCE,
        )
        if (
            fallback_after_error is not None
            and not fallback_active
            and abs(predicted.observation[0] - actual.observation[0]) > fallback_after_error
        ):
            fallback_active = True
            trial["fallback_trigger_at"] = len(trial["steps"])
        trial["episode_return"] += actual.reward
        if actual.terminal:
            trial.update(success=True, termination="goal")
            return
    trial["termination"] = "real_step_limit"


def _train_actor(
    learner: _ActorCritic,
    model: LinePredictor | None,
    rng: np.random.Generator,
    work: dict[str, int],
    logs: list[dict[str, Any]],
    guard: Callable[[], None],
) -> None:
    for epoch in range(ROUNDS):
        for start, goal in STARTS:
            log: dict[str, Any] = dict(epoch=epoch, start=start, goal=goal, returned=False)
            logs.append(log)
            rows = _training_episode(learner, rng, model, start, goal, work, guard)
            log.update(steps=len(rows), reward=sum(row.step.reward for row in rows))
            work["update_attempts"] += 1
            learner.update(rows)
            work["updates_returned"] += 1
            work["update_rows"] += len(rows)
            log["returned"] = True


def _work() -> dict[str, int]:
    return dict.fromkeys(
        (
            "environment_attempts",
            "environments_returned",
            "train_steps_attempted",
            "train_steps_returned",
            "development_steps_attempted",
            "development_steps_returned",
            "forecasts_attempted",
            "forecasts_returned",
            "refused_predictions",
            "actor_calls",
            "update_attempts",
            "updates_returned",
            "update_rows",
            "fit_attempts",
            "fits_returned",
            "fit_rows_attempted",
            "fit_rows_returned",
        ),
        0,
    )


def run_demo() -> dict[str, Any]:
    fit_work = _work()
    report: dict[str, Any] = dict(
        protocol=describe(),
        status="incomplete",
        reason=None,
        fit_work=fit_work,
        train_work={},
        train_rollouts={},
        policies={},
        development_work={},
        trials={},
        summaries={},
    )
    started = perf_counter()
    sampler = ProcessRssSampler()
    try:
        with sampler:

            def guard() -> None:
                if (
                    perf_counter() - started > WALL_SECONDS
                    or sampler.snapshot().peak_bytes > RSS_BYTES
                ):
                    raise ValueError("actor-critic resource budget exhausted")

            guard()
            transitions = collect_line_training(fit_work)
            fit_work["fit_attempts"] += 1
            fit_work["fit_rows_attempted"] += len(transitions)
            model = fit_line_dynamics(transitions, conditioned=True)
            fit_work["fits_returned"] += 1
            fit_work["fit_rows_returned"] += len(transitions)
            learners = {method: _ActorCritic() for method in METHODS}
            for method, learner in learners.items():
                work = report["train_work"][method] = _work()
                logs: list[dict[str, Any]] = []
                report["train_rollouts"][method] = logs
                rng = np.random.default_rng(SEED)
                if method != "frozen":
                    _train_actor(
                        learner, model if method == "imagined" else None, rng, work, logs, guard
                    )
                learner.freeze()
                report["policies"][method] = learner.snapshot()
            for method, learner in learners.items():
                work = report["development_work"][method] = _work()
                trials = report["trials"][method] = []
                for start, goal in CONTROL_CASES:
                    trial: dict[str, Any] = dict(
                        start=start,
                        goal=goal,
                        steps=[],
                        episode_return=0.0,
                        success=False,
                        termination="incomplete",
                    )
                    trials.append(trial)
                    _evaluate(learner, model, trial, work, guard)
                development_rows = [row for trial in trials for row in trial["steps"]]
                report["summaries"][method] = dict(
                    successes=sum(trial["success"] for trial in trials),
                    episode_return=sum(trial["episode_return"] for trial in trials),
                    mean_selected_prediction_error=sum(row["error"] for row in development_rows)
                    / len(development_rows),
                    false_goal=sum(row["false_goal"] for row in development_rows),
                    false_progress=sum(row["false_progress"] for row in development_rows),
                )
                if learner.snapshot() != report["policies"][method]:
                    raise ValueError("development changed a frozen actor or critic")
            sampler.sample()
            guard()
            report["status"] = "complete"
    except (RuntimeError, ValueError, FloatingPointError) as error:
        report.update(status="incomplete", reason=f"{type(error).__name__}: {error}")
    finally:
        report["elapsed_seconds"] = perf_counter() - started
        try:
            report["process_rss"] = asdict(sampler.snapshot())
        except RuntimeError:
            report["process_rss"] = None
    return report
