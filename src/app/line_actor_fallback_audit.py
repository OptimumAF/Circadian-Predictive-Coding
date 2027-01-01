"""Check the actor's post-error switch using supplied, paired development traces.

The two arms pay for their own selected forecasts and physical returns, even
where the actor prefixes coincide. No policy, simulator or predictor is called.
"""

from math import isclose
from typing import Any

from src.core.line_planning import GOAL_TOLERANCE

Record = dict[str, Any]
_RESETS = ((-2, 1), (2, -1), (-1, 1), (1, -1))
_LIMIT = 6
_THRESHOLD = 0.25


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _record(value: Any) -> Record:
    if type(value) is not dict or value.get("role", "development") != "development":
        raise ValueError("expected a development record")
    return value


def _count(value: Any, expected: int) -> None:
    _require(type(value) is int and value == expected, "inconsistent fallback or work count")


def _pair(value: Any) -> tuple[float, float]:
    if type(value) not in (list, tuple) or len(value) != 2:
        raise ValueError("expected a coordinate or probability pair")
    if any(type(v) not in (int, float) or not abs(v) <= 1 for v in value):
        raise ValueError("invalid coordinate or probability")
    return value[0], value[1]


def _outcome(value: Any, goal: float) -> float:
    outcome = _record(value)
    position, target = _pair(outcome.get("observation"))
    _require(target == goal, "changed goal")
    reached = abs(position - goal) <= GOAL_TOLERANCE
    _require(outcome.get("terminal") is reached, "inconsistent terminal flag")
    reward = outcome.get("reward")
    _require(type(reward) in (int, float) and reward == float(reached), "inconsistent reward")
    return position


def _decision(row: Record, position: float, goal: float, latched: bool) -> int:
    _require(_pair(row.get("before")) == (position, goal), "broken observation chain")
    action = row.get("action")
    legal = (1,) if position == -1 else (0,) if position == 1 else (0, 1)
    if type(action) is not int or action not in legal:
        raise ValueError("illegal selected action")
    probabilities = _pair(row.get("probabilities"))
    _require(
        min(probabilities) >= 0
        and isclose(sum(probabilities), 1.0, rel_tol=1e-12)
        and all(a in legal or probabilities[a] == 0 for a in (0, 1)),
        "invalid action distribution",
    )
    if latched:
        _require(action == int(goal > position) and probabilities[action] == 1, "wrong fallback")
    else:
        _require(action == max(legal, key=probabilities.__getitem__), "non-greedy action")
    return action


def _trial(trial: Record, reset: tuple[int, int], reference: list[Record] | None) -> dict[str, int]:
    guarded = reference is not None
    start, target = reset
    _require(
        type(trial.get("start")) is int
        and trial["start"] == start
        and type(trial.get("goal")) is int
        and trial["goal"] == target,
        "wrong reset or order",
    )
    rows = trial.get("steps")
    if type(rows) is not list or not 1 <= len(rows) <= _LIMIT:
        raise ValueError("missing or unbounded trial")
    position, goal = start / 2, target / 2
    trigger = None
    false_goals = false_progress = 0
    for tick, raw in enumerate(rows, 1):
        row = _record(raw)
        action = _decision(row, position, goal, guarded and trigger is not None)
        forecast = _outcome(row.get("predicted"), goal)
        # Compare until AFTER the observation that first justifies a switch.
        if reference is not None and trigger is None:
            _require(tick <= len(reference), "actor prefix ends early")
            shared = reference[tick - 1]
            _require(
                action == shared["action"]
                and _pair(row["probabilities"]) == _pair(shared["probabilities"])
                and _pair(row["predicted"]["observation"])
                == _pair(shared["predicted"]["observation"]),
                "actor prefix differs through the observed trigger",
            )
        actual = _outcome(row.get("actual"), goal)
        _require(actual == position + action - 0.5, "wrong physical displacement")
        error = abs(forecast - actual)
        _require(type(row.get("error")) in (int, float) and row["error"] == error, "wrong error")
        false_goal = abs(forecast - goal) <= GOAL_TOLERANCE and actual != goal
        remaining = abs(position - goal)
        false_move = (
            remaining - abs(forecast - goal) > GOAL_TOLERANCE
            and remaining - abs(actual - goal) <= GOAL_TOLERANCE
        )
        _require(row.get("false_goal") is false_goal, "wrong false goal flag")
        _require(row.get("false_progress") is false_move, "wrong false progress flag")
        false_goals += false_goal
        false_progress += false_move
        if guarded and trigger is None and error > _THRESHOLD:
            trigger = tick
        position = actual
        _require(position != goal or tick == len(rows), "action after real terminal")

    success = position == goal
    _require(success or len(rows) == _LIMIT, "early truncation")
    _require(trial.get("success") is success, "wrong success")
    _require(trial.get("termination") == ("goal" if success else "real_step_limit"), "wrong stop")
    reward = trial.get("episode_return")
    _require(type(reward) in (int, float) and reward == float(success), "wrong actual return")
    prefix = trigger if trigger is not None else len(rows)
    if not guarded:
        _require(
            "fallback_trigger_at" not in trial and "fallback_steps" not in trial,
            "unrestricted arm declares fallback",
        )
    else:
        if trigger is None:
            _require(
                "fallback_trigger_at" in trial and trial["fallback_trigger_at"] is None,
                "spurious trigger",
            )
        else:
            _count(trial.get("fallback_trigger_at"), trigger)
        _count(trial.get("fallback_steps"), len(rows) - prefix)
    return dict(
        steps=len(rows),
        actor_calls=prefix,
        goals=int(success),
        false_goals=false_goals,
        false_progress=false_progress,
        fallback_actions=len(rows) - prefix,
        triggers=int(trigger is not None),
    )


def _work(work: Record, steps: int, calls: int) -> None:
    for name in ("environment_attempts", "environments_returned"):
        _count(work.get(name), len(_RESETS))
    for name in (
        "forecasts_attempted",
        "forecasts_returned",
        "development_steps_attempted",
        "development_steps_returned",
    ):
        _count(work.get(name), steps)
    _count(work.get("actor_calls"), calls)
    for name in (
        "refused_predictions",
        "train_steps_attempted",
        "train_steps_returned",
        "fit_attempts",
        "fits_returned",
        "fit_rows_attempted",
        "fit_rows_returned",
        "update_attempts",
        "updates_returned",
        "update_rows",
    ):
        _count(work.get(name), 0)


def audit_actor_fallback(development: Record) -> Record:
    """Reconcile complete unrestricted and causal_fallback arms of the #575 evaluator.

    Validate recorded decisions and outcomes only. The fallback is reactive:
    a position discrepancy strictly above 0.25 affects the next decision.
    """
    result: Record = {}
    reference: list[list[Record]] = []
    for method in ("unrestricted", "causal_fallback"):
        arm = _record(_record(development).get(method))
        trials = arm.get("trials")
        if type(trials) is not list or len(trials) != len(_RESETS):
            raise ValueError("expected the complete development reset roster")
        totals: dict[str, int] = {}
        for index, reset in enumerate(_RESETS):
            trial = _record(trials[index])
            if method == "unrestricted":
                counts = _trial(trial, reset, None)
                reference.append(trial["steps"])
            else:
                counts = _trial(trial, reset, reference[index])
            for key, count in counts.items():
                totals[key] = totals.get(key, 0) + count
        _work(_record(arm.get("work")), totals["steps"], totals["actor_calls"])
        result[method] = dict(**totals, forecasts=totals["steps"])
    result["paired_actor_steps"] = result["causal_fallback"]["actor_calls"]
    return result
