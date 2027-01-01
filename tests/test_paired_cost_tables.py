"""Invented paired facts only. No study, input files, or output destinations."""

from copy import deepcopy
from typing import Any

import pytest

from scripts.paired_cost_tables import render_csv, render_index

_Row = dict[str, Any]


def _rows() -> list[_Row]:
    # The same directed pair occurs in two families. Deliberately insert fields
    # out of CSV order, including the right arm's smaller cell index first.
    first: _Row = {
        "family": "schedule",
        "left": "z_arm",
        "right": "a_arm",
        "row": 0,
        "seed": 801,
        "right_cell_index": 2,
        "left_cell_index": 5,
        "right_wake_updates": 24,
        "right_applied_replay_updates": 0,
        "right_rejected_executed_replay_updates": 3,
        "right_executed_optimizer_updates": 27,
        "left_wake_updates": 24,
        "left_applied_replay_updates": 4,
        "left_rejected_executed_replay_updates": 1,
        "left_executed_optimizer_updates": 29,
        "difference_a_after_a": -0.375,
        "difference_a_after_b": -0.25,
        "difference_b_after_b": 0.125,
        "difference_final_mean_task_accuracy": -0.0625,
        "difference_signed_forgetting_a": -0.125,
        "final_mean_task_accuracy_status": "estimated",
        "final_mean_task_accuracy_lower": -0.1234567890123456,
        "final_mean_task_accuracy_upper": 0.2,
        "signed_forgetting_a_status": "zero_observed_variance",
        "signed_forgetting_a_lower": None,
        "signed_forgetting_a_upper": None,
        "left_retention_ratio_a": None,
        "left_retention_reason": "zero_a_after_a",
        "right_retention_ratio_a": 0.6666666666666666,
        "right_retention_reason": None,
    }
    second = dict(
        first,
        row=1,
        seed=829,
        left_cell_index=13,
        right_cell_index=10,
        difference_a_after_a=0.25,
        difference_a_after_b=0.375,
        difference_b_after_b=-0.125,
        difference_final_mean_task_accuracy=0.125,
        left_retention_ratio_a=1.25,
        left_retention_reason=None,
        right_retention_ratio_a=0.0,
    )
    third = dict(
        first,
        row=2,
        family="parent",
        left_cell_index=42,
        right_cell_index=39,
        difference_a_after_a=0.5,
        difference_a_after_b=-0.0,
        difference_b_after_b=0.0,
        difference_final_mean_task_accuracy=0.0,
        difference_signed_forgetting_a=0.5,
        final_mean_task_accuracy_status="zero_observed_variance",
        final_mean_task_accuracy_lower=None,
        final_mean_task_accuracy_upper=None,
        signed_forgetting_a_status="estimated",
        signed_forgetting_a_lower=-0.15,
        signed_forgetting_a_upper=0.5123456789012345,
        left_retention_ratio_a=0.0,
        left_retention_reason=None,
        right_retention_ratio_a=None,
        right_retention_reason="zero_a_after_a",
    )
    return [first, second, third]


def test_csv_keeps_both_cost_addresses_full_precision_and_saved_null_reasons() -> None:
    rows = _rows()
    before = deepcopy(rows)
    result = render_csv(rows)
    assert rows == before
    assert result == (
        "row,family,seed,left,right,left_cell_index,right_cell_index,"
        "left_wake_updates,left_applied_replay_updates,left_rejected_executed_replay_updates,"
        "left_executed_optimizer_updates,right_wake_updates,right_applied_replay_updates,"
        "right_rejected_executed_replay_updates,right_executed_optimizer_updates,"
        "difference_a_after_a,difference_a_after_b,difference_b_after_b,"
        "difference_final_mean_task_accuracy,difference_signed_forgetting_a,"
        "final_mean_task_accuracy_status,final_mean_task_accuracy_lower,"
        "final_mean_task_accuracy_upper,signed_forgetting_a_status,signed_forgetting_a_lower,"
        "signed_forgetting_a_upper,left_retention_ratio_a,left_retention_reason,"
        "right_retention_ratio_a,right_retention_reason\n"
        "0,schedule,801,z_arm,a_arm,5,2,24,4,1,29,24,0,3,27,-0.375,-0.25,0.125,-0.0625,-0.125,"
        "estimated,-0.1234567890123456,0.2,zero_observed_variance,,,"
        ",zero_a_after_a,0.6666666666666666,\n"
        "1,schedule,829,z_arm,a_arm,13,10,24,4,1,29,24,0,3,27,0.25,0.375,-0.125,0.125,-0.125,"
        "estimated,-0.1234567890123456,0.2,zero_observed_variance,,,1.25,,0.0,\n"
        "2,parent,801,z_arm,a_arm,42,39,24,4,1,29,24,0,3,27,0.5,-0.0,0.0,0.0,0.5,"
        "zero_observed_variance,,,estimated,-0.15,0.5123456789012345,0.0,,,zero_a_after_a\n"
    )


def test_index_groups_by_family_and_direction_with_inclusive_csv_row_ids() -> None:
    rows = _rows()
    before = deepcopy(rows)
    result = render_index(rows)
    assert rows == before
    assert result.endswith("\n") and not result.endswith("\n\n") and "\r" not in result
    lines = result.splitlines()
    assert [line for line in lines if line.startswith("| ") and "---" not in line] == [
        "| Pair | Family | Left | Right | Rows | Final mean accuracy | Signed forgetting |",
        "| 0 | schedule | z_arm | a_arm | 0\u20131 | estimated [-0.1234567890123456, 0.2] | "
        "zero_observed_variance |",
        "| 1 | parent | z_arm | a_arm | 2\u20132 | zero_observed_variance | "
        "estimated [-0.15, 0.5123456789012345] |",
    ]
    for phrase in ("Left minus right", "95%", "Bonferroni", "zero_a_after_a", "Per-arm", "RSS"):
        assert phrase in result


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("private_note", "do not project"),
        ("left_cell_index", True),
        ("right", "bad|\n# title"),
        ("difference_b_after_b", float("inf")),
        ("right_retention_reason", None),
        ("final_mean_task_accuracy_upper", 0.1),
    ],
)
def test_both_formats_refuse_corrupt_final_row(field: str, bad: object) -> None:
    rows = _rows()
    rows[-1][field] = bad
    for render in (render_csv, render_index):
        with pytest.raises(ValueError):
            render(rows)


@pytest.mark.parametrize("fault", ["missing", "duplicate_seed", "bound_drift", "reopened_pair"])
def test_both_formats_refuse_ambiguous_links_or_intervals(fault: str) -> None:
    rows = _rows()
    if fault == "missing":
        del rows[1]["left_rejected_executed_replay_updates"]
    elif fault == "duplicate_seed":
        rows[1]["seed"] = rows[0]["seed"]
    elif fault == "bound_drift":
        rows[1]["final_mean_task_accuracy_upper"] = 0.21
    elif fault == "reopened_pair":
        rows.append(dict(rows[1], row=3, seed=839, left_cell_index=21, right_cell_index=18))
    else:
        pytest.fail(f"unknown mutation {fault}")
    for render in (render_csv, render_index):
        with pytest.raises(ValueError):
            render(rows)
