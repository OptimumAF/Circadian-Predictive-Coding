"""A compact Markdown index into the admitted historical P6.12a decisions.

The projection checks pair order, duplicated secondary records and all
contexts. Only the two lookup indices and table positions belong here.
"""

from collections.abc import Iterator
from typing import Any


_Record = dict[str, Any]


def _row(*cells: object) -> str:
    def cell(value: object) -> str:
        if value is None:
            return "null"
        if isinstance(value, float):
            return repr(value)
        # Preserve a literal cell on one physical line.
        return (
            str(value)
            .replace("\\", "\\\\")
            .replace("|", "\\|")
            .replace("\r", "\\r")
            .replace("\n", "\\n")
        )

    return "| " + " | ".join(cell(value) for value in cells) + " |"


def _decisions(conclusions: list[_Record]) -> Iterator[str]:
    yield "### Four primary decisions"
    yield ""
    yield _row(
        "H",
        "Title",
        "Question",
        "Status",
        "Zero included",
        "Ineligible",
        "Left favorable",
        "Left unfavorable",
        "Remaining uncertainty",
    )
    yield _row("---", "---", "---", "---", "---:", "---:", "---:", "---:", "---")
    for decision in conclusions:
        counts = decision["context_classification_counts"]
        yield _row(
            decision["hypothesis_id"],
            decision["title"],
            decision["question"],
            decision["status"],
            counts["unresolved_zero_included"],
            counts["interval_ineligible"],
            counts["directional_left_favorable"],
            counts["directional_left_unfavorable"],
            decision["remaining_uncertainty"],
        )


def _pairs(statements: list[_Record]) -> Iterator[str]:
    yield "### Ordered pair crosswalk"
    yield ""
    yield _row(
        "Pair",
        "Family",
        "Contrast",
        "Left",
        "Right",
        "Context",
        "Accuracy ID",
        "Accuracy class",
        "Forgetting ID",
        "Forgetting class",
        "A after A",
        "A after B",
        "B after B",
    )
    yield _row(
        "---:",
        "---",
        "---:",
        "---",
        "---",
        "---",
        "---:",
        "---",
        "---:",
        "---",
        "---:",
        "---:",
        "---:",
    )
    contrast = 0
    for index in range(0, len(statements), 2):
        accuracy, forgetting = statements[index : index + 2]
        if index and accuracy["family"] != statements[index - 1]["family"]:
            contrast = 0
        # Both primary statements link the same three descriptive differences.
        aa, ab, bb = accuracy["secondary_endpoint_summaries"]
        yield _row(
            index // 2,
            accuracy["family"],
            contrast,
            accuracy["left"],
            accuracy["right"],
            ", ".join(accuracy["hypothesis_context"]),
            index,
            accuracy["classification"],
            index + 1,
            forgetting["classification"],
            aa["summary"]["mean"],
            ab["summary"]["mean"],
            bb["summary"]["mean"],
        )
        contrast += 1


def render(view: _Record) -> str:
    """Return just the two tables and their headings, with one terminal LF."""
    lines = [
        *_decisions(view["hypothesis_conclusions"]),
        "",
        *_pairs(view["primary_statements"]),
        "",
    ]
    return "\n".join(lines)
