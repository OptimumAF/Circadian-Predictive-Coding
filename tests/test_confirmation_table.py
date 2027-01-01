"""Small invented presentation facts only. Admission checks belong to the view builder."""

from copy import deepcopy
from typing import Any

from scripts.confirmation_table import render

_Row = dict[str, Any]
_ZERO = "unresolved_zero_included"
_ABSENT = "interval_ineligible"
_PRIVATE = "unused_detail_fixture"


def _pair(
    family: str,
    left: str,
    right: str,
    labels: list[str],
    classes: tuple[str, str],
    values: tuple[float | None, float | None, float | None],
) -> list[_Row]:
    return [
        {
            "family": family,
            "left": left,
            "right": right,
            "hypothesis_context": labels,
            "classification": status,
            "metric": name,
            "summary": {"mean": 0.875, "observations": [_PRIVATE]},
            "secondary_endpoint_summaries": [{"summary": {"mean": v}} for v in values],
        }
        for name, status in zip(
            ("final_mean_task_accuracy", "signed_forgetting_a"), classes, strict=True
        )
    ]


def _view() -> _Row:
    # The overlap and counts are literal input. The renderer must not pool them.
    decisions = []
    for label, included, ineligible in (
        ("H1", 3, 1),
        ("H2", 2, 0),
        ("H3", 5, 1),
        ("H4", 2, 0),
    ):
        decisions.append(
            {
                "hypothesis_id": label,
                "title": f"Title {label}",
                "question": f"Question {label}",
                "status": "unresolved",
                "remaining_uncertainty": f"Limit {label}",
                "statement_ids": [_PRIVATE],
                "context_classification_counts": {
                    "directional_left_unfavorable": 0,
                    "directional_left_favorable": 0,
                    _ABSENT: ineligible,
                    _ZERO: included,
                },
            }
        )
    return {
        "hypothesis_conclusions": decisions,
        "primary_statements": [
            *_pair(
                "sleep",
                "homeostasis_only",
                "neutral_sham",
                ["H3"],
                (_ZERO, _ZERO),
                (-0.012345678901234567, -0.0, 1e-09),
            ),
            *_pair(
                "sleep",
                "gating_reset",
                "gating_sham",
                ["H1", "H3"],
                (_ABSENT, _ZERO),
                (0.0, -0.0625, 0.25),
            ),
            *_pair(
                "combined",
                "full",
                "minus_replay",
                ["H1", "H2", "H3", "H4"],
                (_ZERO, _ZERO),
                (0.5, -0.125, None),
            ),
        ],
    }


def test_should_preserve_unresolved_decisions_and_overlapping_counts() -> None:
    text = render(_view())
    assert "### Four primary decisions" in text
    assert [line for line in text.splitlines() if line.startswith("| H")] == [
        "| H | Title | Question | Status | Zero included | Ineligible | Left favorable | Left unfavorable | Remaining uncertainty |",
        "| H1 | Title H1 | Question H1 | unresolved | 3 | 1 | 0 | 0 | Limit H1 |",
        "| H2 | Title H2 | Question H2 | unresolved | 2 | 0 | 0 | 0 | Limit H2 |",
        "| H3 | Title H3 | Question H3 | unresolved | 5 | 1 | 0 | 0 | Limit H3 |",
        "| H4 | Title H4 | Question H4 | unresolved | 2 | 0 | 0 | 0 | Limit H4 |",
    ]


def test_should_preserve_pair_order_local_indices_classes_and_endpoint_precision() -> None:
    text = render(_view())
    assert "### Ordered pair crosswalk" in text
    pairs = text.split("### Ordered pair crosswalk\n\n")[-1].splitlines()
    assert [line for line in pairs if not line.startswith("| ---")] == [
        "| Pair | Family | Contrast | Left | Right | Context | Accuracy ID | Accuracy class | Forgetting ID | Forgetting class | A after A | A after B | B after B |",
        "| 0 | sleep | 0 | homeostasis_only | neutral_sham | H3 | 0 | unresolved_zero_included | "
        "1 | unresolved_zero_included | -0.012345678901234567 | -0.0 | 1e-09 |",
        "| 1 | sleep | 1 | gating_reset | gating_sham | H1, H3 | 2 | interval_ineligible | "
        "3 | unresolved_zero_included | 0.0 | -0.0625 | 0.25 |",
        "| 2 | combined | 0 | full | minus_replay | H1, H2, H3, H4 | 4 | unresolved_zero_included | "
        "5 | unresolved_zero_included | 0.5 | -0.125 | null |",
    ]


def test_should_emit_identical_public_text_without_mutating_the_projection() -> None:
    view = _view()
    before = deepcopy(view)
    text = render(view)
    assert view == before
    assert text == render(before)
    assert text.endswith("\n") and not text.endswith("\n\n")
    assert "\r" not in text and _PRIVATE not in text and "0.875" not in text


def test_should_keep_escaped_uncertainty_on_one_physical_row() -> None:
    view = _view()
    view["hypothesis_conclusions"][1]["remaining_uncertainty"] = "small | uncertain\r\nA\\B"
    text = render(view)
    assert [line for line in text.splitlines() if line.startswith("| H2 |")] == [
        r"| H2 | Title H2 | Question H2 | unresolved | 2 | 0 | 0 | 0 | small \| uncertain\r\nA\\B |"
    ]
