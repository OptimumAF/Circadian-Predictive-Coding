"""Projected arm facts on a tiny invented grid, without a reader or a dataset."""

from typing import Any

import pytest

import src.app.historical_cost_cells as costs

Row = dict[str, Any]
PLAN = {
    "gating": ((101,), ("ordinary_pc",)),
    "replay": ((101,), ("pc_on",)),
    "sleep": ((151,), ("structure_only",)),
    "combined": ((277, 281), ("full", "minus_replay")),
}
FIELDS = (
    "cell_index",
    "context_index",
    "family",
    "seed",
    "arm",
    "wake_updates",
    "applied_replay_updates",
    "rejected_executed_replay_updates",
    "executed_optimizer_updates",
    "width_initial",
    "parameters_initial",
    "width_after_a",
    "parameters_after_a",
    "width_after_b",
    "parameters_after_b",
)
CAPACITY = {8: 33, 9: 37, 10: 41}
STAGES = ("initial", "after_a", "after_b")


def _cell(
    family: str,
    seed: int,
    arm: str,
    applied: int,
    rejected: int,
    executed: int,
    widths: tuple[int, int, int],
) -> Row:
    checkpoints = [
        {
            "stage": stage,
            "width": width,
            "parameter_count": CAPACITY[width],
            "model_type": "toy",
            "state_sha256": "a" * 64,
            "parameter_sha256": "b" * 64,
        }
        for stage, width in zip(STAGES, widths, strict=True)
    ]
    facts: Row = {"wake_updates": 24, "private_note": "never exported"}
    start, _, end = widths
    if family in ("gating", "replay"):
        facts.update(
            method=arm,
            hidden_width_start=start,
            hidden_width_end=end,
            parameter_count_start=CAPACITY[start],
            parameter_count_end=CAPACITY[end],
        )
    else:
        facts.update(
            name=arm,
            width_initial=start,
            width_final=end,
            width_peak=12,
            parameters_initial=CAPACITY[start],
            parameters_final=CAPACITY[end],
            parameters_peak=49,
        )
    if family == "combined":
        facts.update(applied_replay_updates=applied, rejected_executed_replay_updates=rejected)
    else:
        facts["replay_updates"] = applied
    return {
        "family": family,
        "seed": seed,
        "arm": arm,
        "wake_updates": 24,
        "applied_replay_updates": applied,
        "rejected_executed_replay_updates": rejected,
        "executed_optimizer_updates": executed,
        "checkpoints": checkpoints,
        "method_facts": facts,
    }


def _cells(monkeypatch: pytest.MonkeyPatch) -> list[Row]:
    monkeypatch.setattr(costs, "FAMILIES", PLAN)
    return [
        _cell("gating", 101, "ordinary_pc", 0, 0, 24, (8, 8, 8)),
        _cell("replay", 101, "pc_on", 2, 0, 26, (8, 8, 8)),
        _cell("sleep", 151, "structure_only", 1, 0, 25, (8, 9, 9)),
        _cell("combined", 277, "full", 4, 2, 30, (8, 10, 9)),
        _cell("combined", 277, "minus_replay", 0, 0, 24, (8, 8, 9)),
        _cell("combined", 281, "full", 2, 0, 26, (8, 9, 8)),
        _cell("combined", 281, "minus_replay", 0, 0, 24, (8, 10, 10)),
    ]


def test_context_is_family_specific_and_cells_keep_actual_checkpoint_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = costs.project_cells({"cells": _cells(monkeypatch)})
    # Shared seed labels still point to separate contexts. Only sibling arms
    # share an index. The peak marker and private fields have no public column.
    expected = [
        (0, 0, "gating", 101, "ordinary_pc", 24, 0, 0, 24, 8, 33, 8, 33, 8, 33),
        (1, 1, "replay", 101, "pc_on", 24, 2, 0, 26, 8, 33, 8, 33, 8, 33),
        (2, 2, "sleep", 151, "structure_only", 24, 1, 0, 25, 8, 33, 9, 37, 9, 37),
        (3, 3, "combined", 277, "full", 24, 4, 2, 30, 8, 33, 10, 41, 9, 37),
        (4, 3, "combined", 277, "minus_replay", 24, 0, 0, 24, 8, 33, 8, 33, 9, 37),
        (5, 4, "combined", 281, "full", 24, 2, 0, 26, 8, 33, 9, 37, 8, 33),
        (6, 4, "combined", 281, "minus_replay", 24, 0, 0, 24, 8, 33, 10, 41, 10, 41),
    ]
    assert [tuple(row.values()) for row in rows] == expected
    for row in rows:
        assert tuple(row) == FIELDS
        for key, value in row.items():
            assert type(value) is (str if key in ("family", "arm") else int)


@pytest.mark.parametrize(
    "defect",
    [
        "short_tail",
        "arm_order",
        "float_seed",
        "raw_method",
        "wake_budget",
        "boolean_zero",
        "applied_link",
        "rejected_link",
        "unpaid_rejection",
        "stage_order",
        "middle_capacity",
        "final_identity",
        "bad_digest",
    ],
)
def test_invalid_cell_never_yields_partial_public_rows(
    monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    cells = _cells(monkeypatch)
    full = cells[3]
    match defect:
        case "short_tail":
            cells.pop()
        case "arm_order":
            cells[3], cells[4] = cells[4], cells[3]
        case "float_seed":
            cells[1]["seed"] = 101.0
        case "raw_method":
            cells[1]["method_facts"]["method"] = "pc_off"
        case "wake_budget":
            cells[0]["method_facts"]["wake_updates"] = 23
            cells[0]["wake_updates"] = 23
            cells[0]["executed_optimizer_updates"] = 23
        case "boolean_zero":
            cells[0]["rejected_executed_replay_updates"] = False
        case "applied_link":
            cells[2]["method_facts"]["replay_updates"] = 0
        case "rejected_link":
            full["method_facts"]["rejected_executed_replay_updates"] = 0
        case "unpaid_rejection":
            full["executed_optimizer_updates"] = 28
        case "stage_order":
            full["checkpoints"].reverse()
        case "middle_capacity":
            full["checkpoints"][1]["parameter_count"] = 33
        case "final_identity":
            full["method_facts"]["parameters_final"] = 41
        case "bad_digest":
            cells[-1]["checkpoints"][2]["state_sha256"] = "G" * 64
        case _:
            pytest.fail(f"unexpected control {defect}")
    with pytest.raises(ValueError):
        costs.project_cells({"cells": cells})
