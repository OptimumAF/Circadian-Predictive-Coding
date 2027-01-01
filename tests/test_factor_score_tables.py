"""Pilot contrast text only. All coordinates and decimal spellings are invented."""

from copy import deepcopy
from typing import Any

import pytest

from scripts.factor_score_tables import render

_Row = dict[str, Any]


def _spread(family: str, left: str, right: str, source_line: int, positions: list[int]) -> _Row:
    # Present the keys in a different order from the public table. The guide
    # supplies strings, so neither the fixture nor its expectations derive scores.
    metrics = {
        "b_after_b": {"mean": "-0.030120", "sample_sd": "0.012300"},
        "a_after_b": {"mean": "0.000000", "sample_sd": "0.010203"},
        "a_after_a": {"mean": "0.040050", "sample_sd": "0.120030"},
        "signed_forgetting_a": {"mean": "-0.000000", "sample_sd": "0.000000"},
        "final_mean_task_accuracy": {"mean": "-0.072301", "sample_sd": "0.006450"},
    }
    if family == "combined":
        metrics["a_after_b"]["mean"] = "+0.000000"
        metrics["signed_forgetting_a"]["mean"] = "+0.123400"
    row: _Row = {
        "family": family,
        "left": left,
        "right": right,
        "source_line": source_line,
        "pair_indices": positions,
        "metrics": metrics,
    }
    if family == "parent":
        row["accuracy_source_line"] = 762
    return row


def _view() -> _Row:
    return {
        "families": {
            "parent": {"spreads": [_spread("parent", "toy_parent", "fixed", 701, [0, 11, 22])]},
            "combined": {"spreads": [_spread("combined", "toy_full", "wide12", 389, [0, 13, 26])]},
            "schedule": {
                "spreads": [
                    _spread("schedule", "zeta", "alpha", 57, [0, 7, 14]),
                    _spread("schedule", "alpha", "zeta", 58, [1, 8, 15]),
                ]
            },
        }
    }


def test_sections_keep_saved_decimal_text_direction_and_local_offsets() -> None:
    view = _view()
    before = deepcopy(view)
    result = render(view)
    assert view == before
    assert result.endswith("\n") and not result.endswith("\n\n") and "\r" not in result
    assert len(result.encode("utf-8")) <= 64 * 1024
    lines = result.splitlines()
    assert [line for line in lines if line.startswith("### ")] == [
        "### Schedule",
        "### Combined",
        "### Parent",
    ]
    assert [line for line in lines if line.startswith("Source: ")] == [
        "Source: `docs/p63-schedule-factor-development-results.md`",
        "Source: `docs/p63-combined-factor-development-results.md`",
        "Source: `docs/p63-parent-factor-development-results.md`",
    ]
    header = (
        "| Row | Guide line | Pairs | Left | Right | A after A | A after B | B after B | "
        "Final mean | Forgetting |"
    )
    assert [line for line in lines if line.startswith("| Row |")] == [header, header, header]
    assert [line for line in lines if line.startswith(("| 0 |", "| 1 |"))] == [
        "| 0 | 57 | 0, 7, 14 | `zeta` | `alpha` | 0.040050 ± 0.120030 | 0.000000 ± 0.010203 | "
        "-0.030120 ± 0.012300 | -0.072301 ± 0.006450 | -0.000000 ± 0.000000 |",
        "| 1 | 58 | 1, 8, 15 | `alpha` | `zeta` | 0.040050 ± 0.120030 | 0.000000 ± 0.010203 | "
        "-0.030120 ± 0.012300 | -0.072301 ± 0.006450 | -0.000000 ± 0.000000 |",
        "| 0 | 389 | 0, 13, 26 | `toy_full` | `wide12` | 0.040050 ± 0.120030 | +0.000000 ± 0.010203 | "
        "-0.030120 ± 0.012300 | -0.072301 ± 0.006450 | +0.123400 ± 0.000000 |",
        "| 0 | 701, 762 | 0, 11, 22 | `toy_parent` | `fixed` | 0.040050 ± 0.120030 | "
        "0.000000 ± 0.010203 | -0.030120 ± 0.012300 | -0.072301 ± 0.006450 | -0.000000 ± 0.000000 |",
    ]


def test_only_public_spread_cells_affect_the_table() -> None:
    view = _view()
    clean = render(view)
    marker = "private_marker|must_never_appear"
    view["inputs"] = {"path": marker}
    family = view["families"]["combined"]
    family["original"] = {"pid": marker}
    family["cells"] = [{"id": marker}]
    family["pairs"] = [{"body": marker}]
    family["spreads"][0]["detail"] = marker
    family["spreads"][0]["metrics"]["a_after_b"]["note"] = marker
    assert render(view) == clean
    assert marker not in clean


@pytest.mark.parametrize(
    ("key", "invalid"),
    [
        ("family", "schedule"),
        ("left", "column|break"),
        ("right", "broken`\n### title"),
        ("source_line", 0),
        ("accuracy_source_line", True),
        ("pair_indices", [0, 11]),
        ("pair_indices", [0, 11, 11]),
    ],
)
def test_malformed_last_row_cannot_change_provenance_or_inject_markdown(
    key: str, invalid: object
) -> None:
    view = _view()
    view["families"]["parent"]["spreads"][0][key] = invalid
    with pytest.raises(ValueError):
        render(view)


@pytest.mark.parametrize("fault", ["empty_family", "rounded_mean", "negative_sd"])
def test_missing_rows_or_altered_public_spelling_abort_render(fault: str) -> None:
    view = _view()
    group = view["families"]["combined"]
    metric = group["spreads"][0]["metrics"]["a_after_b"]
    if fault == "empty_family":
        group["spreads"] = []
    elif fault == "rounded_mean":
        metric["mean"] = "+0.00"
    elif fault == "negative_sd":
        metric["sample_sd"] = "-0.010203"
    else:
        pytest.fail(f"unknown fault {fault}")
    with pytest.raises(ValueError):
        render(view)
