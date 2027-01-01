"""Copy the three sealed outer-selection score tables in producer order."""

from math import isfinite
from typing import Any

_Row = dict[str, Any]
_FIELDS = ("a_after_a", "a_after_b", "b_after_b", "final_mean_task_accuracy", "signed_forgetting_a")
_RATIO = "retention_ratio_a"

# Freeze the declarations from the three factor manifests and development
# producers here. Importing their factories would construct live configurations.
SEEDS = {"schedule": (79, 83, 89), "combined": (263, 269, 271), "parent": (347, 349, 353)}
_METHODS = ("backprop", "pc", "neutral")
_POLICIES = ("periodic", "adaptive", "no_sleep")
_POLICY_PAIRS = (("periodic", "no_sleep"), ("adaptive", "no_sleep"), ("adaptive", "periodic"))
_OFF = ("backprop_off", "pc_off", "neutral_off")
_FULL = (
    "full",
    "minus_replay",
    "minus_gating",
    "minus_structure",
    "minus_schedule",
    "minus_difficulty",
    "minus_homeostasis",
    "minus_reset",
)
_REPLAY = ("backprop_full_replay", "pc_full_replay", "neutral_full_replay")
_GROWTH = ("usage_growth", "scheduled_growth", "random_growth")
_WIDE = ("backprop_13_off", "pc_13_off")
ARMS = {
    "schedule": tuple(f"{method}_{policy}" for policy in _POLICIES for method in _METHODS)
    + ("backprop_12_no_sleep", "pc_12_no_sleep"),
    "combined": _OFF
    + _REPLAY
    + _FULL
    + ("periodic_structure_only", "backprop_14_off", "pc_14_off"),
    "parent": _OFF + _GROWTH + _WIDE,
}
CONTRASTS = {
    "schedule": tuple(
        (f"{method}_{left}", f"{method}_{right}")
        for method in _METHODS
        for left, right in _POLICY_PAIRS
    ),
    "combined": (
        tuple(("full", name) for name in _FULL[1:])
        + tuple(("full", name) for name in ARMS["combined"] if name not in _FULL)
        + (
            ("backprop_full_replay", "backprop_off"),
            ("pc_full_replay", "pc_off"),
            ("neutral_full_replay", "neutral_off"),
            ("backprop_14_off", "backprop_off"),
            ("pc_14_off", "pc_off"),
            ("periodic_structure_only", "neutral_off"),
        )
    ),
    "parent": (
        (
            ("usage_growth", "scheduled_growth"),
            ("usage_growth", "random_growth"),
            ("scheduled_growth", "random_growth"),
        )
        + tuple((growth, control) for growth in _GROWTH for control in (*_OFF, *_WIDE))
        + (("backprop_13_off", "backprop_off"), ("pc_13_off", "pc_off"))
    ),
}
_PARITY = {
    "schedule": tuple((f"pc_{policy}", f"neutral_{policy}") for policy in _POLICIES),
    "combined": (("pc_off", "neutral_off"), ("pc_full_replay", "neutral_full_replay")),
    "parent": (("pc_off", "neutral_off"),),
}


def _records(value: Any) -> list[_Row]:
    if type(value) is not list or any(type(row) is not dict for row in value):
        raise ValueError("expected ordered historical factor records")
    return value


def _scores(arm: _Row, name: str) -> _Row:
    if arm.keys() != {"name", *_FIELDS, _RATIO} or arm["name"] != name:
        raise ValueError("historical arm or score fields differ")
    for field in _FIELDS:
        value = arm[field]
        low = -1.0 if field == "signed_forgetting_a" else 0.0
        if type(value) is not float or not low <= value <= 1.0:
            raise ValueError("invalid historical development score")
    ratio = arm[_RATIO]
    if arm["a_after_a"] == 0.0:
        if ratio is not None:
            raise ValueError("zero baseline requires unavailable retention")
    elif type(ratio) is not float or not isfinite(ratio) or ratio < 0:
        raise ValueError("invalid historical retention ratio")
    return {key: arm[key] for key in (*_FIELDS, _RATIO)}


def _differences(pair: _Row, left: str, right: str, scores: dict[str, _Row]) -> _Row:
    if pair.keys() != {"left", "right", *_FIELDS} or pair["left"] != left or pair["right"] != right:
        raise ValueError("historical contrast order or fields differ")
    # Exact values are bound by the original byte pins. Check direction and
    # ties against the two recorded cells without subtracting their scores.
    for field in _FIELDS:
        value = pair[field]
        a, b = scores[left][field], scores[right][field]
        limit = 2.0 if field == "signed_forgetting_a" else 1.0
        if (
            type(value) is not float
            or not -limit <= value <= limit
            or (value > 0) != (a > b)
            or (value < 0) != (a < b)
        ):
            raise ValueError("historical contrast differs from the stored endpoint order")
    return {key: pair[key] for key in _FIELDS}


def endpoints(kind: str, result: _Row, request: _Row) -> _Row:
    """Expose only original scores and contrasts, with ledger-compatible pointers."""
    if type(kind) is not str or kind not in SEEDS:
        raise ValueError("unknown historical factor")
    manifest = request.get("manifest")
    if type(manifest) is not dict:
        raise ValueError("missing historical factor declaration")
    arms = manifest.get("arms")
    if kind != "schedule":
        arms = [arm.get("name") for arm in _records(arms)]
    seeds = manifest.get("seeds")
    if (
        type(seeds) is not list
        or any(type(seed) is not int for seed in seeds)
        or seeds != list(SEEDS[kind])
        or arms != list(ARMS[kind])
    ):
        raise ValueError("historical factor seed or arm declaration differs")
    cells, pairs = [], []
    for index, (seed, row) in enumerate(
        zip(seeds, _records(result.get("scored_seeds")), strict=True)
    ):
        if (
            row.keys() != {"seed", "arms", "contrasts"}
            or type(row["seed"]) is not int
            or row["seed"] != seed
        ):
            raise ValueError("historical development row differs")
        root = f"/scored_seeds/{index}"
        scores = {}
        for position, (name, arm) in enumerate(zip(arms, _records(row["arms"]), strict=True)):
            scores[name] = _scores(arm, name)
            cells.append(
                {
                    "family": kind,
                    "seed": seed,
                    "arm": name,
                    "scores": scores[name],
                    "result_pointer": f"{root}/arms/{position}",
                }
            )
        if any(scores[left] != scores[right] for left, right in _PARITY[kind]):
            raise ValueError("historical neutral PC controls differ")
        ordered = zip(CONTRASTS[kind], _records(row["contrasts"]), strict=True)
        for position, ((left, right), pair) in enumerate(ordered):
            pairs.append(
                {
                    "family": kind,
                    "seed": seed,
                    "left": left,
                    "right": right,
                    "origin": "original_stored_contrast",
                    "result_pointer": f"{root}/contrasts/{position}",
                    "differences": _differences(pair, left, right, scores),
                }
            )
    return {"cells": cells, "pairs": pairs}
