"""Inert Markdown addresses and public labels. No appendix or reader calls."""

from copy import deepcopy
from typing import Any

import pytest

from scripts.primary_line_tables import render_csv, render_index

_Row = dict[str, Any]
_UNRESOLVED = "unresolved_zero_included"
_INELIGIBLE = "interval_ineligible"
_FIRST = "0e" * 32
_SECOND = "a6" * 32
_THIRD = "c3" * 32
_LAST = "f0" * 32


def _rows() -> list[_Row]:
    # Repeated arm names expose grouping by label without the family.
    # Key insertion order intentionally differs from CSV order. Lengths include LF.
    return [
        {
            "line": 74,
            "offset": 8261,
            "length": 178,
            "sha256": _FIRST,
            "classification": _UNRESOLVED,
            "statement_id": "gating/z_arm/a_arm/final_mean_task_accuracy",
            "source_pointer": "/analysis/families/0/contrasts/0/metrics/3",
        },
        {
            "line": 75,
            "offset": 8439,
            "length": 215,
            "sha256": _SECOND,
            "classification": _INELIGIBLE,
            "statement_id": "gating/z_arm/a_arm/signed_forgetting_a",
            "source_pointer": "/analysis/families/0/contrasts/0/metrics/4",
        },
        {
            "line": 76,
            "offset": 8654,
            "length": 233,
            "sha256": _THIRD,
            "classification": _INELIGIBLE,
            "statement_id": "replay/z_arm/a_arm/final_mean_task_accuracy",
            "source_pointer": "/analysis/families/1/contrasts/0/metrics/3",
        },
        {
            "line": 77,
            "offset": 8887,
            "length": 169,
            "sha256": _LAST,
            "classification": _UNRESOLVED,
            "statement_id": "replay/z_arm/a_arm/signed_forgetting_a",
            "source_pointer": "/analysis/families/1/contrasts/0/metrics/4",
        },
    ]


def test_csv_keeps_lf_in_lengths_and_the_saved_pointer_for_each_metric() -> None:
    rows = _rows()
    before = deepcopy(rows)
    csv = render_csv(rows)
    assert rows == before
    assert csv == (
        "statement_id,classification,source_pointer,offset,length,sha256,line\n"
        "gating/z_arm/a_arm/final_mean_task_accuracy,unresolved_zero_included,"
        f"/analysis/families/0/contrasts/0/metrics/3,8261,178,{_FIRST},74\n"
        "gating/z_arm/a_arm/signed_forgetting_a,interval_ineligible,"
        f"/analysis/families/0/contrasts/0/metrics/4,8439,215,{_SECOND},75\n"
        "replay/z_arm/a_arm/final_mean_task_accuracy,interval_ineligible,"
        f"/analysis/families/1/contrasts/0/metrics/3,8654,233,{_THIRD},76\n"
        "replay/z_arm/a_arm/signed_forgetting_a,unresolved_zero_included,"
        f"/analysis/families/1/contrasts/0/metrics/4,8887,169,{_LAST},77\n"
    )


def test_index_restarts_contrasts_but_keeps_global_rows_and_physical_lines() -> None:
    rows = _rows()
    before = deepcopy(rows)
    index = render_index(rows)
    assert rows == before
    assert index.startswith("### Primary statement locations\n")
    assert index.endswith("\n") and not index.endswith("\n\n") and "\r" not in index
    lines = index.splitlines()
    assert [line for line in lines if line.startswith("| ") and "---" not in line] == [
        "| Pair | Family | Contrast | Left | Right | Accuracy row | Accuracy line | "
        "Accuracy class | Forgetting row | Forgetting line | Forgetting class |",
        "| 0 | gating | 0 | z_arm | a_arm | 0 | 74 | unresolved_zero_included | 1 | 75 | "
        "interval_ineligible |",
        "| 1 | replay | 0 | z_arm | a_arm | 2 | 76 | interval_ineligible | 3 | 77 | "
        "unresolved_zero_included |",
    ]
    for digest in (_FIRST, _SECOND, _THIRD, _LAST):
        assert digest not in index


def _refuse(rows: list[_Row]) -> None:
    for render in (render_csv, render_index):
        with pytest.raises(ValueError):
            render(deepcopy(rows))


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("summary", {"private": "invented"}),
        ("length", True),
        ("line", 78),
        ("offset", 8886),
        ("sha256", "F" * 64),
        ("classification", "directional_left_favorable"),
        ("statement_id", "replay/a_arm/z_arm/signed_forgetting_a"),
        ("source_pointer", "/analysis/families/1/contrasts/0/metrics/3"),
    ],
)
def test_both_formats_refuse_a_corrupt_final_address(key: str, bad: object) -> None:
    rows = _rows()
    rows[-1][key] = bad
    _refuse(rows)


def test_consistent_arm_labels_cannot_inject_a_new_table_column_or_heading() -> None:
    rows = _rows()
    for row in rows[:2]:
        row["statement_id"] = row["statement_id"].replace("z_arm", "bad|\n# title")
    _refuse(rows)


def test_an_unpaired_final_accuracy_never_creates_a_partial_locator() -> None:
    _refuse(_rows()[:-1])
