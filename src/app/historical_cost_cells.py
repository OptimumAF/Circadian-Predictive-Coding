"""Check ordered P6.11 compact cost cells and expose only recorded public scalars."""

import re
from typing import Any

from src.app.historical_matrix_rows import FAMILIES

_Row = dict[str, Any]
_STAGES = ("initial", "after_a", "after_b")
_WORK = (
    "wake_updates",
    "applied_replay_updates",
    "rejected_executed_replay_updates",
    "executed_optimizer_updates",
)
_CELL_KEYS = {"family", "seed", "arm", "checkpoints", "method_facts", *_WORK}
_POINT_KEYS = {
    "stage",
    "width",
    "parameter_count",
    "model_type",
    "state_sha256",
    "parameter_sha256",
}


def _count(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer cost count")
    return value


def _updates(cell: _Row, facts: _Row, family: str) -> dict[str, int]:
    # The three earlier families recorded committed work as replay_updates
    # and did not charge a separate rejected-replay counter.
    simple = family in ("gating", "replay", "sleep")
    replay = "replay_updates" if simple else "applied_replay_updates"
    rejected = "rejected_executed_replay_updates"
    raw = (
        _count(facts["wake_updates"]),
        _count(facts[replay]),
        _count(facts.get(rejected, 0) if simple else facts[rejected]),
    )
    work = {key: _count(cell[key]) for key in _WORK}
    if raw[0] != 24 or tuple(work.values()) != (*raw, sum(raw)):
        raise ValueError("recorded optimizer work differs from the original method")
    return work


def _capacities(points: Any, facts: _Row, simple: bool) -> dict[str, int]:
    if type(points) is not list or len(points) != len(_STAGES):
        raise ValueError("expected three original checkpoints")
    result = {}
    for stage, point in zip(_STAGES, points, strict=True):
        if type(point) is not dict or point.keys() != _POINT_KEYS or point["stage"] != stage:
            raise ValueError("cost checkpoint fields or order differ")
        model = point["model_type"]
        if type(model) is not str or not model.strip() or model != points[0]["model_type"]:
            raise ValueError("inconsistent checkpoint model")
        for key in ("state_sha256", "parameter_sha256"):
            if type(point[key]) is not str or not re.fullmatch("[a-f0-9]{64}", point[key]):
                raise ValueError("invalid checkpoint reference")
        width = _count(point["width"])
        parameters = _count(point["parameter_count"])
        if not width or parameters != 4 * width + 1:
            raise ValueError("inconsistent checkpoint geometry")
        result[f"width_{stage}"] = width
        result[f"parameters_{stage}"] = parameters

    # Keep the middle checkpoint independent of the terminal value and transient peak.
    for stage, suffix in (
        ("initial", "start" if simple else "initial"),
        ("after_b", "end" if simple else "final"),
    ):
        width_key = f"hidden_width_{suffix}" if simple else f"width_{suffix}"
        count_key = f"parameter_count_{suffix}" if simple else f"parameters_{suffix}"
        if (
            _count(facts[width_key]) != result[f"width_{stage}"]
            or _count(facts[count_key]) != result[f"parameters_{stage}"]
        ):
            raise ValueError("checkpoint and original method capacities differ")
    return result


def _project(cell: _Row, index: int, context: int, family: str, seed: int, arm: str) -> _Row:
    if (
        type(cell) is not dict
        or cell.keys() != _CELL_KEYS
        or cell["family"] != family
        or _count(cell["seed"]) != seed
        or cell["arm"] != arm
    ):
        raise ValueError("cost cell fields or identity differ")
    facts = cell["method_facts"]
    simple = family in ("gating", "replay")
    if type(facts) is not dict or facts["method" if simple else "name"] != arm:
        raise ValueError("cost method identity differs")
    return {
        "cell_index": index,
        "context_index": context,
        "family": family,
        "seed": seed,
        "arm": arm,
        **_updates(cell, facts, family),
        **_capacities(cell["checkpoints"], facts, simple),
    }


def project_cells(value: _Row) -> list[_Row]:
    """Use the fixed family, seed and arm order after whole-input admission."""
    cells = value.get("cells")
    size = sum(len(seeds) * len(arms) for seeds, arms in FAMILIES.values())
    if type(cells) is not list or len(cells) != size:
        raise ValueError("incomplete cost cell inventory")
    rows: list[_Row] = []
    context = 0
    try:
        for family, (seeds, arms) in FAMILIES.items():
            for seed in seeds:
                for arm in arms:
                    index = len(rows)
                    rows.append(_project(cells[index], index, context, family, seed, arm))
                context += 1
    except KeyError as error:
        raise ValueError("missing original method or checkpoint fact") from error
    return rows
