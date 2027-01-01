"""Score only the command prefixes actually executed in public-cue DEV trials.

Inputs are the development traces and counters of complete actuator reports.
Output is one coverage, control and cost summary per phase, method and cue.
No environment/model calls, fitting, file access or selected-arm comparison.
"""

from math import dist, fsum
from typing import Any

from src.core.line_planning import GOAL_TOLERANCE

Record = dict[str, Any]
_METHODS = {
    "line_actuator_recurring_residual_replay_v1": (
        "frozen",
        "current_twice",
        "opposite_cue_replay",
    ),
    "line_actuator_matched_native_wake_v1": ("bp", "pc", "neutral-cpc", "active-cpc"),
}
_CUES = (0, 1, 0, 1)
_GOALS = (-1, 1)
_STEP_LIMIT = 6


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _object(value: Any) -> dict[Any, Any]:
    if type(value) is not dict:
        raise ValueError("expected an actuator record")
    if "role" in value and value["role"] != "development":
        raise ValueError("unexpected readout role")
    return value


def _sequence(value: Any, low: int, high: int) -> list[Any] | tuple[Any, ...]:
    if type(value) not in (list, tuple) or not low <= len(value) <= high:
        raise ValueError("unexpected actuator sequence or length")
    return value


def _count(value: Any) -> int:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("expected a nonnegative integer counter")
    return value


def _state(value: Any, goal: float) -> tuple[float, float]:
    x, y = _sequence(value, 2, 2)
    if (
        type(x) not in (float, int)
        or not abs(x) <= 1.0 + 1e-12
        or type(y) not in (float, int)
        or y != goal
    ):
        raise ValueError("invalid position or changed goal")
    return x, y


def _forecast_summary(errors: list[float], false_goals: int) -> Record:
    return dict(
        count=len(errors),
        mean_error=fsum(errors) / len(errors) if errors else None,
        false_imagined_goals=false_goals,
    )


def _trial(
    trial: Record,
    cue: int,
    goal: int,
    counts: dict[str, int],
    errors: tuple[list[float], list[float]],
) -> None:
    _require(type(trial.get("goal")) is int and trial["goal"] == goal, "wrong development goal")
    steps = _sequence(trial.get("steps"), 1, _STEP_LIMIT)
    position, target = 0.0, goal / 2
    pending: tuple[int, tuple[float, float]] | None = None
    reason = "real_step_limit"
    for tick, raw in enumerate(steps):
        row = _object(raw)
        _require(_count(row.get("tick")) == tick, "nonconsecutive decision ticks")
        before = _state(row.get("before"), target)
        _require(before[0] == position, "broken observation chain or wrong reset")
        attempts, refused = (
            _count(row.get("imagined_attempts")),
            _count(row.get("imagined_refused")),
        )
        root_width = 1 if abs(position) == 1 else 2
        # Each expanded, nonterminal first prediction adds two candidate commands.
        _require(
            root_width <= attempts <= 3 * root_width
            and (attempts - root_width) % 2 == 0
            and refused <= attempts,
            "invalid planning counters",
        )
        counts["planning_ns"] += _count(row.get("planning_ns"))
        counts["imagined_attempts"] += attempts
        counts["imagined_refused"] += refused
        if "action" not in row:
            _require(
                tick == len(steps) - 1
                and attempts - refused == (attempts - root_width) // 2
                and not {
                    "observed",
                    "terminal",
                    "imagined_states",
                    "imagined_actions",
                }.intersection(row),
                "invalid refused plan",
            )
            reason = "no_valid_plan"
            counts["no_plan"] += 1
            break
        actions = _sequence(row.get("imagined_actions"), 1, 2)
        states = [_state(s, target) for s in _sequence(row.get("imagined_states"), 2, 3)]
        _require(
            len(states) == len(actions) + 1
            and states[0] == before
            and all(type(a) is int and a in (0, 1) for a in actions)
            and type(row["action"]) is int
            and row["action"] == actions[0]
            and attempts - refused >= len(actions)
            and (len(actions) == 1 or attempts > root_width)
            and (len(actions) == 1) == (abs(states[1][0] - target) <= GOAL_TOLERANCE),
            "invalid selected actuator plan",
        )
        observed = _state(row.get("observed"), target)
        _require(
            observed[0] - position == (actions[0] - 0.5) * (1 - 2 * cue),
            "inconsistent executed command",
        )
        position = observed[0]
        terminal = position == target
        _require(row.get("terminal") is terminal, "inconsistent terminal flag")
        error = dist(states[1], observed)
        false_goal = len(actions) == 1 and not terminal
        logged = row.get("one_step_error")
        _require(
            type(logged) in (int, float)
            and logged == error
            and row.get("false_imagined_goal") is false_goal,
            "one-step receipt differs from observed outcome",
        )
        errors[0].append(error)
        counts["false_first"] += int(false_goal)
        # Replanning can abandon the forecast's second command. Keep the original
        # endpoint only when both commands were executed in this very episode.
        if pending is not None:
            command, endpoint = pending
            if command == actions[0]:
                errors[1].append(dist(endpoint, observed))
                counts["false_second"] += int(
                    abs(endpoint[0] - target) <= GOAL_TOLERANCE and not terminal
                )
            else:
                counts["replanned"] += 1
        if len(actions) == 2:
            pending = (actions[1], states[2])
        else:
            pending = None
            counts["short_plans"] += 1
        if terminal:
            _require(tick == len(steps) - 1, "additional step after goal")
            reason = "goal"
            break
    else:
        _require(len(steps) == _STEP_LIMIT, "unterminated control prefix")
    counts["second_unexecuted"] += int(pending is not None)
    success = reason == "goal"
    reward = trial.get("episode_return")
    _require(
        trial.get("termination") == reason
        and trial.get("success") is success
        and type(reward) in (int, float)
        and reward == float(success),
        "inconsistent trial outcome",
    )
    counts["successes"] += int(success)
    counts["return_total"] += int(trial["episode_return"])


def _summarize(readout: Record, cue: int) -> Record:
    errors: tuple[list[float], list[float]] = ([], [])
    counts = dict.fromkeys(
        (
            "successes",
            "return_total",
            "no_plan",
            "imagined_attempts",
            "imagined_refused",
            "planning_ns",
            "short_plans",
            "replanned",
            "second_unexecuted",
            "false_first",
            "false_second",
        ),
        0,
    )
    for goal, trial in zip(_GOALS, _sequence(readout.get("trials"), 2, 2), strict=True):
        _trial(_object(trial), cue, goal, counts, errors)
    _require(
        _count(readout.get("goals_reached")) == counts["successes"],
        "development success count differs",
    )
    return dict(
        trials=2,
        one_step=_forecast_summary(errors[0], counts.pop("false_first")),
        two_step=_forecast_summary(errors[1], counts.pop("false_second")),
        **counts,
    )


def audit_actuator_forecasts(report: Record) -> list[Record]:
    """Group complete development windows by method, phase and observed cue.

    Public protocol v1 declares a fixed four-phase A/B/A/B schedule, two
    development goals per readout and six decisions at most per goal. This
    reader checks those receipts, not the producer's model or training history.
    """
    protocol = _object(_object(report).get("protocol"))
    identifier = protocol.get("protocol_id")
    if type(identifier) is not str or identifier not in _METHODS:
        raise ValueError("unsupported public actuator protocol")
    methods = _METHODS[identifier]
    _require(
        report.get("status") == "complete"
        and report.get("reason") is None
        and protocol.get("final_evaluation") is False
        and _count(protocol.get("development_start")) == 0
        and _count(protocol.get("updates_per_phase")) == 4
        and _count(protocol.get("label_delay")) == 1
        and _count(protocol.get("replay_max_entries")) == 2
        and type(protocol.get("train_goal")) is int
        and protocol["train_goal"] == 2
        and tuple(_sequence(protocol.get("methods"), len(methods), len(methods))) == methods,
        "complete public-cue development comparison required",
    )
    for key, declared in (("phase_cues", _CUES), ("development_goals", _GOALS)):
        values = _sequence(protocol.get(key), len(declared), len(declared))
        _require(
            all(type(i) is int for i in values) and tuple(values) == declared,
            "wrong public-cue schedule",
        )
    result = []
    for index, raw in enumerate(_sequence(report.get("phases"), 4, 4)):
        phase = _object(raw)
        active = _CUES[index]
        _require(
            _count(phase.get("index")) == index and _count(phase.get("cue")) == active,
            "wrong phase identity",
        )
        development = _object(phase.get("development"))
        _require(development.keys() == set(methods), "development arms differ")
        for method in methods:
            pair = _object(development[method])
            if all(type(k) is int for k in pair) and pair.keys() == {0, 1}:
                readouts = (pair[0], pair[1])
            elif pair.keys() == {"0", "1"}:
                readouts = (pair["0"], pair["1"])
            else:
                raise ValueError("development requires both public cue keys")
            for cue, readout in enumerate(readouts):
                result.append(
                    dict(
                        phase=index,
                        method=method,
                        cue=cue,
                        active=cue == active,
                        **_summarize(_object(readout), cue),
                    )
                )
    work = _object(report.get("work"))
    # Each public readout also paid two validation commands outside closed-loop trials.
    imagined = sum(r["imagined_attempts"] for r in result)
    validation = 2 * len(result)
    controls = sum(r["one_step"]["count"] for r in result)
    for name, total in (
        ("forecasts", imagined),
        ("validation_forecasts", validation),
        ("development_steps", validation + controls),
    ):
        _require(
            _count(work.get(name + "_attempted")) == _count(work.get(name + "_returned")) == total,
            "development work counters differ",
        )
    _require(
        _count(work.get("imagined_nodes_refused")) == sum(r["imagined_refused"] for r in result),
        "refused work counters differ",
    )
    return result
