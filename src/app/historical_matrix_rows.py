"""Check the already pinned P6.9a matrix against its stored endpoint records."""

from collections import Counter
import re
from typing import Any

_Row = dict[str, Any]
_Cell = tuple[str, int, str]
_SHARED = (101, 103, 107, 109, 113, 127, 131, 137, 139, 149)
_OFF = ("backprop_off", "pc_off", "neutral_off")

# The published matrix omits the manifest. Freeze its original order here
# instead of invoking configuration factories or accepting first-seen labels.
FAMILIES: dict[str, tuple[tuple[int, ...], tuple[str, ...]]] = {
    "gating": (_SHARED, ("ordinary_pc", "neutral_circadian", "chemical_gating")),
    "replay": (
        _SHARED,
        (
            "backprop_off",
            "backprop_on",
            "pc_off",
            "pc_on",
            "circadian_off",
            "circadian_on",
            "backprop_width12_off",
            "pc_width12_off",
        ),
    ),
    "sleep": (
        (151, 157, 163, 167, 173, 179, 181, 191, 193, 197),
        (
            "backprop_8",
            "pc_8",
            "neutral_sham",
            "structure_only",
            "homeostasis_only",
            "gating_sham",
            "gating_reset",
            "backprop_12",
            "pc_12",
        ),
    ),
    "schedule": (
        (199, 211, 223, 227, 229, 233, 239, 241, 251, 257),
        tuple(
            f"{method}_{policy}"
            for policy in ("periodic", "adaptive", "no_sleep")
            for method in ("backprop", "pc", "neutral")
        )
        + ("backprop_12_no_sleep", "pc_12_no_sleep"),
    ),
    "combined": (
        (277, 281, 283, 293, 307, 311, 313, 317, 331, 337),
        _OFF
        + (
            "backprop_full_replay",
            "pc_full_replay",
            "neutral_full_replay",
            "full",
            "minus_replay",
            "minus_gating",
            "minus_structure",
            "minus_schedule",
            "minus_difficulty",
            "minus_homeostasis",
            "minus_reset",
            "periodic_structure_only",
            "backprop_14_off",
            "pc_14_off",
        ),
    ),
    "parent": (
        (359, 367, 373, 379, 383, 389, 397, 401, 409, 419),
        _OFF
        + ("usage_growth", "scheduled_growth", "random_growth", "backprop_13_off", "pc_13_off"),
    ),
}
_ZERO_BASE = {("schedule", 233, "pc_12_no_sleep"), ("parent", 373, "pc_13_off")}
_ENDPOINTS = ("a_after_a", "a_after_b", "b_after_b")
_UNMEASURED = {
    "value": None,
    "status": "unmeasured",
    "reason": "not_declared_before_task_b_arrival",
    "endpoint_pointer": None,
}
_FORWARD = {"value": None, "reason": "b_after_a_and_untrained_reference_not_declared"}


def _identity(row: _Row, cell: _Cell) -> None:
    if type(row["seed"]) is not int or (row["family"], row["seed"], row["arm"]) != cell:
        raise ValueError("matrix row or endpoint identity differs")


def _value(item: _Row, expected: float | None, reason: str | None = None) -> None:
    actual = item["value"]
    if actual is not None and type(actual) not in (float, int):
        raise ValueError("invalid stored matrix number")
    if actual != expected or item["reason"] != reason:
        raise ValueError("matrix metric or null reason differs")


def _endpoints(
    row: _Row, cell: _Cell, index: int, roles: dict[tuple[int, str], str]
) -> tuple[float, float, float]:
    (aa, unknown), (ab, bb) = row["accuracy_matrix"]
    if unknown != _UNMEASURED or row["forward_transfer_b"] != _FORWARD:
        raise ValueError("future B and forward transfer must remain unmeasured")
    for offset, (slot, item, name) in enumerate(
        zip((aa, ab, bb), row["endpoints"], _ENDPOINTS, strict=True)
    ):
        pointer = f"/endpoint_evaluations/{3 * index + offset}"
        record = item["record"]
        _identity(record, cell)
        phase, checkpoint = name.split("_after_")
        digest = record["role_sha256"]
        if (
            item["pointer"] != pointer
            or slot["endpoint_pointer"] != pointer
            or slot["status"] != "measured"
            or record["endpoint"] != name
            or record["checkpoint"] != checkpoint
            or record["phase"] != phase
            or not re.fullmatch("[0-9a-f]{64}", digest)
            or roles.setdefault((cell[1], phase), digest) != digest
        ):
            raise ValueError("matrix endpoint pointer, status or role differs")
        count = record["result"]["correct_count"]
        if (
            type(record["example_count"]) is not int
            or record["example_count"] != 40
            or record["result"]["failure"] is not None
            or type(count) is not int
            or not 0 <= count <= 40
        ):
            raise ValueError("invalid stored endpoint counts")
        _value(slot, count / 40)
        _value(row["metrics"][name], slot["value"])
    return aa["value"], ab["value"], bb["value"]


def _direction(row: _Row, cell: _Cell, aa: float, ab: float, bb: float) -> str:
    metrics = row["metrics"]
    if set(metrics) != {
        *_ENDPOINTS,
        "final_mean_task_accuracy",
        "signed_forgetting_a",
        "retention_ratio_a",
    }:
        raise ValueError("matrix metric scope changed")
    _value(metrics["final_mean_task_accuracy"], (ab + bb) / 2)
    _value(metrics["signed_forgetting_a"], aa - ab)
    if (aa == 0) != (cell in _ZERO_BASE):
        raise ValueError("unexpected matrix retention denominator")
    if aa == 0:
        _value(metrics["retention_ratio_a"], None, "zero_a_after_a")
    else:
        _value(metrics["retention_ratio_a"], ab / aa)
    transfer = row["backward_transfer_a"]
    _value(transfer, ab - aa)
    direction = "positive" if ab > aa else "negative" if ab < aa else "zero"
    if (
        transfer["direction"] != direction
        or transfer["interpretation"] != "descriptive_a_after_b_minus_a_after_a_same_stored_roles"
    ):
        raise ValueError("matrix backward transfer differs")
    return direction


def validate_rows(matrix: _Row) -> None:
    """Check the complete published grid, including the two undefined retention ratios."""
    order = (
        (family, seed, arm)
        for family, (seeds, arms) in FAMILIES.items()
        for seed in seeds
        for arm in arms
    )
    roles: dict[tuple[int, str], str] = {}
    directions: Counter[str] = Counter()
    try:
        for index, (row, cell) in enumerate(zip(matrix["rows"], order, strict=True)):
            _identity(row, cell)
            if (
                row["score_role"] != "independent_confirmation_final_test"
                or row["original_cell_failure"] is not None
            ):
                raise ValueError("unexpected matrix score role or failed cell")
            values = _endpoints(row, cell, index, roles)
            directions[_direction(row, cell, *values)] += 1
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("malformed historical matrix row") from exc
    if directions != {"positive": 241, "negative": 87, "zero": 232}:
        raise ValueError("published backward direction counts differ")
