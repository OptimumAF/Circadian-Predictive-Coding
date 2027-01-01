"""Reconcile delayed TRAIN exposure for the two public-cue LineNavigation protocols.

Only checks supplied row receipts and work totals. It never consumes development
readouts, fits a predictor, advances a simulator or selects a learning arm.
"""

from math import fsum, isfinite
from typing import Any

Record = dict[str, Any]
_CONVENTIONAL = "line_actuator_recurring_residual_replay_v1"
_NATIVE = "line_actuator_matched_native_wake_v1"
_ROSTERS = {
    _CONVENTIONAL: ("frozen", "current_twice", "opposite_cue_replay"),
    _NATIVE: ("bp", "pc", "neutral-cpc", "active-cpc"),
}
_CUES = (0, 1, 0, 1)
_ROWS = 4


def _record(value: Any) -> Record:
    if type(value) is not dict or value.get("role", "train") != "train":
        raise ValueError("expected an actuator TRAIN record")
    return value


def _rows(value: Any, length: int) -> list[Any] | tuple[Any, ...]:
    if type(value) not in (list, tuple) or len(value) != length:
        raise ValueError("wrong TRAIN schedule length")
    return value


def _integer(value: Any, expected: int, field: str) -> None:
    if type(value) is not int or value != expected:
        raise ValueError(f"inconsistent {field}")


def _number(value: Any) -> float:
    if type(value) not in (int, float):
        raise ValueError("expected numeric TRAIN gain")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("TRAIN gain exceeds float range") from exc
    if not isfinite(value):
        raise ValueError("expected finite TRAIN gain")
    return value


def _protocol(report: Record) -> tuple[tuple[str, ...], bool]:
    protocol = _record(report.get("protocol"))
    identity = protocol.get("protocol_id")
    if type(identity) is not str or identity not in _ROSTERS:
        raise ValueError("unsupported public-cue replay protocol")
    methods = _ROSTERS[identity]
    if (
        report.get("status") != "complete"
        or report.get("reason") is not None
        or protocol.get("final_evaluation") is not False
        or tuple(_rows(protocol.get("methods"), len(methods))) != methods
    ):
        raise ValueError("complete public-cue TRAIN comparison required")
    for name, expected in (
        ("label_delay", 1),
        ("updates_per_phase", _ROWS),
        ("train_goal", 2),
        ("development_start", 0),
        ("replay_max_entries", 2),
    ):
        _integer(protocol.get(name), expected, name)
    for cue, expected in zip(_rows(protocol.get("phase_cues"), len(_CUES)), _CUES, strict=True):
        _integer(cue, expected, "cue schedule")
    for goal, expected in zip(_rows(protocol.get("development_goals"), 2), (-1, 1), strict=True):
        _integer(goal, expected, "TRAIN/development split")
    if identity == _CONVENTIONAL:
        _integer(protocol.get("calibration_cue"), 0, "calibration cue")
        for expected, action in enumerate(_rows(protocol.get("calibration_actions"), 2)):
            _integer(action, expected, "calibration command")
    return methods, identity == _NATIVE


def _check_paid_rows(
    report: Record, methods: tuple[str, ...], totals: dict[str, Record], native: bool
) -> None:
    work = _record(report.get("work"))
    steps = _ROWS * len(_CUES)
    for kind, count in (
        ("calibration_steps", 0 if native else 2),
        ("train_steps", steps),
        ("train_forecasts", steps * len(methods)),
    ):
        for suffix in ("attempted", "returned"):
            key = f"{kind}_{suffix}"
            _integer(work.get(key), count, key)
    arms = _record(report.get("arms"))
    if arms.keys() != set(methods):
        raise ValueError("wrong work roster")
    for name, totals_for_arm in totals.items():
        counters = _record(arms[name])
        for key, expected in (
            ("updates_attempted", totals_for_arm["updates"]),
            ("updates_returned", totals_for_arm["updates"]),
            ("exposures_returned", sum(totals_for_arm["uses_by_tick"])),
            ("replay_rows", len(totals_for_arm["replay_ages"])),
        ):
            _integer(counters.get(key), expected, key)


def _check_native_states(value: Any, methods: tuple[str, ...], updates: int) -> None:
    states = _record(value)
    if states.keys() != set(methods):
        raise ValueError("unexpected native state roster")
    for name in methods:
        state = _record(states[name])
        _integer(state.get("completed_updates"), updates, "native updates")
        _integer(state.get("training_examples"), 2 * updates, "native examples")


def audit_actuator_replay(report: Record) -> dict[str, Record]:
    """Return TRAIN usage by feature tick, replay ages, and prearrival errors by phase.

    Accept the #538 or #540 in-memory mapping, including JSON-decoded arrays.
    Ages subtract the source feature tick from the consuming feature tick.
    """
    methods, native = _protocol(_record(report))
    if native:
        _check_native_states(report.get("initial_native_states"), methods, 0)
    updating = tuple(name for name in methods if name != "frozen")
    latest: dict[int, int] = {}
    result: dict[str, Record] = {
        name: dict(updates=0, uses_by_tick=[0] * (_ROWS * len(_CUES)), replay_ages=[], phases=[])
        for name in methods
    }
    for index, raw in enumerate(_rows(report.get("phases"), len(_CUES))):
        phase = _record(raw)
        cue = _CUES[index]
        _integer(phase.get("index"), index, "phase index")
        _integer(phase.get("cue"), cue, "phase cue")
        for name in methods:
            result[name]["phases"].append(dict(index=index, cue=cue, errors=[], actions=[0, 0]))
        for offset, raw_row in enumerate(_rows(phase.get("train"), _ROWS)):
            row = _record(raw_row)
            tick = index * _ROWS + offset
            _integer(row.get("feature_tick"), tick, "feature tick")
            _integer(row.get("label_tick"), tick + 1, "label tick")
            _integer(row.get("action"), offset % 2, "TRAIN command")
            gain = _number(row.get("observed_gain"))
            if gain != 1 - 2 * cue:
                raise ValueError("inconsistent signed physical gain")
            predictions = _record(row.get("predictions"))
            receipts = _record(row.get("updates"))
            if predictions.keys() != set(methods) or receipts.keys() != set(updating):
                raise ValueError("unexpected forecast or update roster")
            for name in methods:
                entry = result[name]["phases"][-1]
                entry["errors"].append(abs(_number(predictions[name]) - gain))
            for name in updating:
                # Equal totals alone cannot distinguish stale same-sign rows.
                prior = latest.get(1 - cue) if name != "current_twice" else None
                second = tick if prior is None else prior
                receipt = _record(receipts[name])
                _integer(receipt.get("second_row_tick"), second, "second row identity")
                if (
                    receipt.get("returned") is not True
                    or receipt.get("replayed") is not (prior is not None)
                    or "native_failure" in receipt
                ):
                    raise ValueError("missing update or wrong replay flag")
                arm = result[name]
                arm["updates"] += 1
                if prior is not None:
                    arm["replay_ages"].append(tick - prior)
                for source in (tick, second):
                    arm["uses_by_tick"][source] += 1
                    arm["phases"][-1]["actions"][source % 2] += 1
            latest[cue] = tick
        for name in methods:
            summary = result[name]["phases"][-1]
            errors = summary.pop("errors")
            summary.update(
                first_error=errors[0], mean_absolute_error=fsum(e / _ROWS for e in errors)
            )
        if native:
            _check_native_states(phase.get("native_states"), methods, (index + 1) * _ROWS)
    _integer(report.get("replay_peak_entries"), len(latest), "replay peak")
    _check_paid_rows(report, methods, result, native)
    return result
