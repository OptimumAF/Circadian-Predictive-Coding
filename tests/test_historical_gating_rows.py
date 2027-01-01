"""Invented development cells for the historical gating projection."""

from hashlib import sha256
from typing import Any

import pytest

from src.app.historical_gating_rows import project

Row = dict[str, Any]
ROLES = {
    "a_train": 72,
    "a_inner_guard": 24,
    "a_outer_selection": 24,
    "b_train": 36,
    "b_inner_guard": 12,
    "b_outer_selection": 12,
}
WORK = {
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
ARMS = ("ordinary_pc", "neutral_circadian", "chemical_gating")
MINIMA = {41: 0.25, 43: 0.5, 59: 0.75}


def _digest(seed: int, label: str) -> str:
    return sha256(f"invented:{seed}:{label}".encode()).hexdigest()


def _method(seed: int, name: str) -> Row:
    gated = name == "chemical_gating"
    return {
        "method": name,
        "initial_parameter_sha256": _digest(seed, "initial"),
        "final_parameter_sha256": _digest(seed, "gated" if gated else "control"),
        "minimum_plasticity": {
            "ordinary_pc": None,
            "neutral_circadian": 1.0,
            "chemical_gating": MINIMA[seed],
        }[name],
        "development": {
            "a_after_a": 0.625 if gated else 0.75,
            "a_after_b": 0.875,
            "b_after_b": 0.625,
            "signed_forgetting": -0.25 if gated else -0.125,
            "final_mean_task_accuracy": 0.75,
        },
        **WORK,
    }


def _result() -> Row:
    return {
        "seed_results": [
            {
                "seed": seed,
                "source_role_counts": ROLES.copy(),
                "source_role_hashes": {key: _digest(seed, key) for key in ROLES},
                "methods": [_method(seed, name) for name in ARMS],
            }
            for seed in (41, 43, 59)
        ]
    }


def test_project_preserves_negative_forgetting_ties_and_only_public_scalars() -> None:
    expected = [
        {
            "seed": seed,
            "method": name,
            "a_after_a": initial,
            "a_after_b": 0.875,
            "b_after_b": 0.625,
            "signed_forgetting": forgetting,
            "final_mean_task_accuracy": 0.75,
            "minimum_plasticity": minimum,
            **WORK,
        }
        for seed, active_minimum in MINIMA.items()
        for name, initial, forgetting, minimum in (
            ("ordinary_pc", 0.75, -0.125, None),
            ("neutral_circadian", 0.75, -0.125, 1.0),
            ("chemical_gating", 0.625, -0.25, active_minimum),
        )
    ]
    assert project(_result()) == expected


@pytest.mark.parametrize(
    "fault",
    [
        "seed_order",
        "arm_order",
        "role_count",
        "role_digest",
        "initial_mismatch",
        "control_digest",
        "control_score",
        "boolean_work",
        "width_change",
        "inactive_gate",
        "nonfinite",
        "final_drift",
        "forgetting_tie",
    ],
)
def test_reject_changed_last_seed(fault: str) -> None:
    result = _result()
    seeds = result["seed_results"]
    last = seeds[-1]
    ordinary, neutral, gated = last["methods"]
    if fault == "seed_order":
        seeds.reverse()
    elif fault == "arm_order":
        last["methods"].reverse()
    elif fault == "role_count":
        last["source_role_counts"]["b_outer_selection"] = 11
    elif fault == "role_digest":
        last["source_role_hashes"]["b_inner_guard"] = "z" * 64
    elif fault == "initial_mismatch":
        gated["initial_parameter_sha256"] = _digest(59, "different")
    elif fault == "control_digest":
        neutral["final_parameter_sha256"] = gated["final_parameter_sha256"]
    elif fault == "control_score":
        ordinary["development"]["signed_forgetting"] = 0.125
    elif fault == "boolean_work":
        gated["replay_updates"] = False
    elif fault == "width_change":
        gated["hidden_width_end"] = 9
    elif fault == "inactive_gate":
        gated["minimum_plasticity"] = 1.0
    elif fault == "nonfinite":
        gated["development"]["a_after_a"] = float("nan")
    elif fault == "final_drift":
        gated["development"]["b_after_b"] = 0.75
    elif fault == "forgetting_tie":
        gated["development"]["signed_forgetting"] = -0.125
    with pytest.raises(ValueError):
        project(result)
