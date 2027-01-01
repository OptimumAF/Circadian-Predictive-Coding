"""Invented development cells and stored contrasts with independent manifest declarations."""

from typing import Any

import pytest

from src.app.historical_factor_endpoints import endpoints

Row = dict[str, Any]
SEEDS = {"schedule": (79, 83, 89), "combined": (263, 269, 271), "parent": (347, 349, 353)}
METHODS = ("backprop", "pc", "neutral")
OFF = ("backprop_off", "pc_off", "neutral_off")
REPLAY = ("backprop_full_replay", "pc_full_replay", "neutral_full_replay")
REMOVALS = (
    "minus_replay",
    "minus_gating",
    "minus_structure",
    "minus_schedule",
    "minus_difficulty",
    "minus_homeostasis",
    "minus_reset",
)
STRUCTURE = ("periodic_structure_only", "backprop_14_off", "pc_14_off")
GROWTH = ("usage_growth", "scheduled_growth", "random_growth")
REFERENCES = OFF + ("backprop_13_off", "pc_13_off")
ARMS = {
    "schedule": tuple(
        f"{method}_{policy}"
        for policy in ("periodic", "adaptive", "no_sleep")
        for method in METHODS
    )
    + ("backprop_12_no_sleep", "pc_12_no_sleep"),
    "combined": OFF + REPLAY + ("full",) + REMOVALS + STRUCTURE,
    "parent": OFF + GROWTH + REFERENCES[-2:],
}
PAIRS = {
    "schedule": tuple(
        pair
        for name in METHODS
        for pair in (
            (f"{name}_periodic", f"{name}_no_sleep"),
            (f"{name}_adaptive", f"{name}_no_sleep"),
            (f"{name}_adaptive", f"{name}_periodic"),
        )
    ),
    "combined": tuple(("full", name) for name in REMOVALS + OFF + REPLAY + STRUCTURE)
    + (
        ("backprop_full_replay", "backprop_off"),
        ("pc_full_replay", "pc_off"),
        ("neutral_full_replay", "neutral_off"),
        ("backprop_14_off", "backprop_off"),
        ("pc_14_off", "pc_off"),
        ("periodic_structure_only", "neutral_off"),
    ),
    "parent": (
        ("usage_growth", "scheduled_growth"),
        ("usage_growth", "random_growth"),
        ("scheduled_growth", "random_growth"),
    )
    + tuple((growth, reference) for growth in GROWTH for reference in REFERENCES)
    + (("backprop_13_off", "backprop_off"), ("pc_13_off", "pc_off")),
}

# Use literal stored values throughout, including an undefined ratio and signed gains.
BASE = {
    "a_after_a": 0.5,
    "a_after_b": 0.75,
    "b_after_b": 0.5,
    "final_mean_task_accuracy": 0.625,
    "signed_forgetting_a": -0.25,
    "retention_ratio_a": 1.5,
}
ZERO_BASE = {
    "a_after_a": 0.0,
    "a_after_b": 0.5,
    "b_after_b": 0.75,
    "final_mean_task_accuracy": 0.625,
    "signed_forgetting_a": -0.5,
    "retention_ratio_a": None,
}
TIE = {
    "a_after_a": 0.0,
    "a_after_b": 0.0,
    "b_after_b": 0.0,
    "final_mean_task_accuracy": 0.0,
    "signed_forgetting_a": 0.0,
}
LOSS = {
    "a_after_a": -0.5,
    "a_after_b": -0.25,
    "b_after_b": 0.25,
    "final_mean_task_accuracy": 0.0,
    "signed_forgetting_a": -0.25,
}
GAIN = {
    "a_after_a": 0.5,
    "a_after_b": 0.25,
    "b_after_b": -0.25,
    "final_mean_task_accuracy": 0.0,
    "signed_forgetting_a": 0.25,
}


def _records(kind: str) -> tuple[Row, Row]:
    names = ARMS[kind]
    manifest_arms = list(names) if kind == "schedule" else [{"name": name} for name in names]
    request = {"manifest": {"seeds": list(SEEDS[kind]), "arms": manifest_arms}}
    special = {"schedule": "backprop_periodic", "combined": "full", "parent": "usage_growth"}[kind]
    seeds = []
    for seed in SEEDS[kind]:
        arms = [{"name": name, **(ZERO_BASE if name == special else BASE)} for name in names]
        contrasts = []
        for left, right in PAIRS[kind]:
            values = LOSS if left == special else GAIN if right == special else TIE
            contrasts.append({"left": left, "right": right, **values})
        seeds.append({"seed": seed, "arms": arms, "contrasts": contrasts})
    return {"scored_seeds": seeds}, request


@pytest.mark.parametrize(
    "kind,cell_count,pair_count", [("schedule", 33, 27), ("combined", 51, 66), ("parent", 24, 60)]
)
def test_exact_order_values_and_pointers(kind: str, cell_count: int, pair_count: int) -> None:
    result, request = _records(kind)
    cells, pairs = [], []
    for i, seed in enumerate(SEEDS[kind]):
        source = result["scored_seeds"][i]
        for j, name in enumerate(ARMS[kind]):
            scores = source["arms"][j].copy()
            assert scores.pop("name") == name
            cells.append(
                {
                    "family": kind,
                    "seed": seed,
                    "arm": name,
                    "result_pointer": f"/scored_seeds/{i}/arms/{j}",
                    "scores": scores,
                }
            )
        for j, (left, right) in enumerate(PAIRS[kind]):
            differences = source["contrasts"][j].copy()
            assert (differences.pop("left"), differences.pop("right")) == (left, right)
            pairs.append(
                {
                    "family": kind,
                    "seed": seed,
                    "left": left,
                    "right": right,
                    "origin": "original_stored_contrast",
                    "result_pointer": f"/scored_seeds/{i}/contrasts/{j}",
                    "differences": differences,
                }
            )
    assert len(cells) == cell_count
    assert len(pairs) == pair_count
    assert endpoints(kind, result, request) == {"cells": cells, "pairs": pairs}


@pytest.mark.parametrize(
    "kind,fault",
    [
        ("schedule", "rebound_seeds"),
        ("combined", "rebound_arms"),
        ("parent", "pair_order"),
        ("schedule", "boolean_delta"),
        ("parent", "invented_ratio"),
        ("combined", "extra_field"),
        ("combined", "replay_parity"),
        ("schedule", "nonfinite_score"),
        ("parent", "pair_direction"),
    ],
)
def test_reject_drift_in_frozen_declarations_or_saved_values(kind: str, fault: str) -> None:
    result, request = _records(kind)
    seeds = result["scored_seeds"]
    last = seeds[-1]
    if fault == "rebound_seeds":
        request["manifest"]["seeds"].reverse()
        seeds.reverse()
    elif fault == "rebound_arms":
        request["manifest"]["arms"].reverse()
        for seed in seeds:
            seed["arms"].reverse()
    elif fault == "pair_order":
        last["contrasts"].reverse()
    elif fault == "boolean_delta":
        last["contrasts"][-1]["a_after_a"] = False
    elif fault == "invented_ratio":
        last["arms"][3]["retention_ratio_a"] = 0.0
    elif fault == "extra_field":
        last["contrasts"][-1]["private_worker"] = "invented"
    elif fault == "replay_parity":
        last["arms"][5]["retention_ratio_a"] = 1.25
    elif fault == "nonfinite_score":
        last["arms"][-1]["b_after_b"] = float("nan")
    elif fault == "pair_direction":
        last["contrasts"][0]["signed_forgetting_a"] = 0.25
    with pytest.raises(ValueError):
        endpoints(kind, result, request)
