"""Reconcile pinned P6.3 outer-development rows with the historical report in memory."""

from typing import Any

from src.app.historical_sleep_cells import ARMS, SEEDS
from src.app.historical_sleep_preflight import _match

# Published descriptive labels only. The saved seed rows contain no cross-seed summary.
PUBLISHED = {
    "path": "docs/p63-sleep-factor-development-results.md",
    "sha256": "1022e60b4d2b8335d3433fc4d81c82a3617e513081278e20ad6f2ffe58d28d1f",
    "structure_delta_mean": "-.013889",
    "structure_delta_mean_sd": ".024056",
    "structure_delta_forget": "+.027778",
    "structure_delta_forget_sd": ".048113",
    "homeostasis": "exactly zero",
    "gating_reset": "exactly zero",
}

# Why this: the published six-decimal accuracies identify unique multiples of
# 1/24, 1/24 and 1/12 respectively. Check full precision without subtracting
# rounded display values. These constants are checks, never replacement rows.
_ACCURACY_UNITS = {
    67: (
        (22, 22, 12),
        (10, 22, 9),
        (10, 22, 9),
        (12, 22, 9),
        (10, 22, 9),
        (10, 22, 9),
        (10, 22, 9),
        (22, 22, 12),
        (0, 17, 11),
    ),
    71: (
        (24, 23, 11),
        (23, 23, 12),
        (23, 23, 12),
        (23, 23, 11),
        (23, 23, 12),
        (23, 23, 12),
        (23, 23, 12),
        (24, 24, 11),
        (24, 24, 11),
    ),
    73: (
        (23, 23, 11),
        (24, 24, 11),
        (24, 24, 11),
        (24, 24, 11),
        (24, 24, 11),
        (24, 24, 11),
        (24, 24, 11),
        (22, 23, 11),
        (22, 22, 11),
    ),
}
_PAIRS = (
    ("structure_only", "neutral_sham"),
    ("homeostasis_only", "neutral_sham"),
    ("gating_reset", "gating_sham"),
)
_FIELDS = (
    "a_after_a",
    "a_after_b",
    "b_after_b",
    "final_mean_task_accuracy",
    "signed_forgetting_a",
)


def _validate_seed(row: dict[str, Any], seed: int) -> None:
    if row.keys() != {"seed", "arms", "contrasts"} or type(row["seed"]) is not int:
        raise ValueError("invalid historical scored seed")
    if row["seed"] != seed or type(row["arms"]) is not list or type(row["contrasts"]) is not list:
        raise ValueError("historical sleep score order or shape differs")
    by_name = {}
    for arm, name, units in zip(row["arms"], ARMS, _ACCURACY_UNITS[seed], strict=True):
        aa, ab, bb = units[0] / 24, units[1] / 24, units[2] / 12
        _match(
            arm,
            {
                "name": name,
                "a_after_a": aa,
                "a_after_b": ab,
                "b_after_b": bb,
                "final_mean_task_accuracy": (ab + bb) / 2,
                "signed_forgetting_a": aa - ab,
                "retention_ratio_a": ab / aa if aa > 0 else None,
            },
            "development arm",
        )
        by_name[name] = arm

    for contrast, (left, right) in zip(row["contrasts"], _PAIRS, strict=True):
        differences = {field: by_name[left][field] - by_name[right][field] for field in _FIELDS}
        _match(contrast, {"left": left, "right": right, **differences}, "paired contrast")


def validate_scores(result: dict[str, Any]) -> None:
    """Check every saved arm and paired difference after the train reference gate."""
    rows = result.get("scored_seeds")
    if type(rows) is not list:
        raise ValueError("expected ordered historical sleep scores")
    for row, seed in zip(rows, SEEDS, strict=True):
        if type(row) is not dict:
            raise ValueError("invalid historical sleep score record")
        _validate_seed(row, seed)
