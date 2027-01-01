"""Project the pinned development-only gating pilot without recomputing scores."""

import re
from typing import Any

_Row = dict[str, Any]
SEEDS = (41, 43, 59)
ARMS = ("ordinary_pc", "neutral_circadian", "chemical_gating")
_ROLES = {
    "a_train": 72,
    "a_inner_guard": 24,
    "a_outer_selection": 24,
    "b_train": 36,
    "b_inner_guard": 12,
    "b_outer_selection": 12,
}
_WORK = {
    "wake_updates": 24,
    "train_presentations": 1296,
    "latent_iterations": 48,
    "example_inference_iterations": 2592,
    "sleep_attempts": 0,
    "replay_updates": 0,
    "hidden_width_start": 8,
    "hidden_width_end": 8,
    "parameter_count_start": 33,
    "parameter_count_end": 33,
}
_SCORES = ("a_after_a", "a_after_b", "b_after_b", "signed_forgetting", "final_mean_task_accuracy")
_DIGESTS = ("initial_parameter_sha256", "final_parameter_sha256")


def _digest(value: object) -> bool:
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _methods(row: _Row, seed: int) -> list[_Row]:
    if (
        type(row) is not dict
        or row.keys() != {"seed", "source_role_counts", "source_role_hashes", "methods"}
        or type(row["seed"]) is not int
        or row["seed"] != seed
    ):
        raise ValueError("gating development seed or fields differ")
    counts, hashes = row["source_role_counts"], row["source_role_hashes"]
    if (
        type(counts) is not dict
        or counts != _ROLES
        or any(type(count) is not int for count in counts.values())
        or type(hashes) is not dict
        or hashes.keys() != _ROLES.keys()
        or not all(_digest(item) for item in hashes.values())
    ):
        raise ValueError("gating development roles differ")
    methods = row["methods"]
    if type(methods) is not list or len(methods) != len(ARMS):
        raise ValueError("gating requires two controls and one treatment")
    return methods


def _cell(seed: int, name: str, method: _Row) -> _Row:
    if (
        type(method) is not dict
        or method.keys() != {"method", "development", "minimum_plasticity", *_DIGESTS, *_WORK}
        or method["method"] != name
        or not all(_digest(method[key]) for key in _DIGESTS)
        or any(type(method[key]) is not int or method[key] != count for key, count in _WORK.items())
    ):
        raise ValueError("gating method order, identity, work or capacity differs")
    scores = method["development"]
    if type(scores) is not dict or scores.keys() != set(_SCORES):
        raise ValueError("incomplete gating scores")
    for key, value in scores.items():
        low = -1.0 if key == "signed_forgetting" else 0.0
        if type(value) is not float or not low <= value <= 1.0:
            raise ValueError("invalid gating development value")
    return {
        "seed": seed,
        "method": name,
        **{key: scores[key] for key in _SCORES},
        "minimum_plasticity": method["minimum_plasticity"],
        **{key: method[key] for key in _WORK},
    }


def _compare(methods: list[_Row]) -> None:
    ordinary, neutral, gating = methods
    if (
        len({item["initial_parameter_sha256"] for item in methods}) != 1
        or ordinary["final_parameter_sha256"] != neutral["final_parameter_sha256"]
        or ordinary["development"] != neutral["development"]
    ):
        raise ValueError("gating initialization or control parity differs")
    minimum = gating["minimum_plasticity"]
    if (
        ordinary["minimum_plasticity"] is not None
        or type(neutral["minimum_plasticity"]) is not float
        or neutral["minimum_plasticity"] != 1.0
        or type(minimum) is not float
        or not 0.2 <= minimum < 1.0
    ):
        raise ValueError("gating plasticity facts differ")
    # These ties and directions belong only to this historical pair. The
    # smaller signed forgetting coincided with a lower starting A score.
    control = neutral["development"]
    active = gating["development"]
    if (
        any(
            active[key] != control[key]
            for key in ("a_after_b", "b_after_b", "final_mean_task_accuracy")
        )
        or active["a_after_a"] >= control["a_after_a"]
        or active["signed_forgetting"] >= control["signed_forgetting"]
    ):
        raise ValueError("stored gating comparison differs")


def project(result: _Row) -> list[_Row]:
    """Return nine scalar rows in the original seed and method order."""
    seeds = result.get("seed_results")
    if type(seeds) is not list or len(seeds) != len(SEEDS):
        raise ValueError("incomplete gating development records")
    rows = []
    for seed, record in zip(SEEDS, seeds, strict=True):
        methods = _methods(record, seed)
        for name, method in zip(ARMS, methods, strict=True):
            rows.append(_cell(seed, name, method))
        _compare(methods)
    return rows
