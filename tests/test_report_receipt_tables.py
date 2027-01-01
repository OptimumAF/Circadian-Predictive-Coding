"""Public receipt columns on eight fabricated process records. No input files."""

from copy import deepcopy
from typing import Any

import pytest

from scripts.report_receipt_tables import render_csv, render_index

_Row = dict[str, Any]
_FAMILIES = (
    "derived-matrix",
    "derived-resources",
    "derived-retention-costs",
    "derived-confirmation-report",
)
_TIMES = (0, 1.2345678901234567, 119.99999999999999, 4.25, 5.5, 5.5, 179.75, 0.0)
_HEADER = (
    "family,attempt,protocol_id,validation_scope,source_map_sha256,"
    "derivative_validation_elapsed_seconds,request_bytes,request_sha256,result_bytes,"
    "result_sha256,markdown_bytes,markdown_sha256,audit_bytes,audit_sha256"
)


def _rows() -> list[_Row]:
    # Reversing insertion order catches projections that publish dict.values().
    # The retention receipts have equal clocks but distinct requests and audits.
    rows: list[_Row] = []
    for pair, family in enumerate(_FAMILIES):
        for attempt in ("original", "repeat"):
            ordinal = len(rows)
            row: _Row = {
                "audit_sha256": f"a{ordinal}" * 32,
                "audit_bytes": 900 + ordinal,
                "markdown_sha256": f"c{pair}" * 32,
                "markdown_bytes": 700 + pair,
                "result_sha256": f"d{pair}" * 32,
                "result_bytes": 500 + pair,
                "request_sha256": f"b{ordinal}" * 32,
                "request_bytes": 300 + ordinal,
                "source_map_sha256": f"e{pair}" * 32,
                "derivative_validation_elapsed_seconds": _TIMES[ordinal],
                "validation_scope": f"scope_{pair}",
                "protocol_id": f"fixture_{pair}",
                "attempt": attempt,
                "family": family,
            }
            rows.append(row)
    return rows


def test_csv_keeps_two_distinct_clock_and_receipt_records_per_shared_publication() -> None:
    rows = _rows()
    before = deepcopy(rows)
    text = render_csv(rows)
    assert rows == before
    assert text.endswith("\n") and "\r" not in text
    assert len(text.encode("utf-8")) <= 32 * 1024
    lines = text.splitlines()
    assert lines[0] == _HEADER
    assert len(lines) == 9
    for ordinal, (line, elapsed) in enumerate(zip(lines[1:], _TIMES, strict=True)):
        family, attempt = divmod(ordinal, 2)
        assert line.split(",") == [
            _FAMILIES[family],
            ("original", "repeat")[attempt],
            f"fixture_{family}",
            f"scope_{family}",
            f"e{family}" * 32,
            str(elapsed),
            str(300 + ordinal),
            f"b{ordinal}" * 32,
            str(500 + family),
            f"d{family}" * 32,
            str(700 + family),
            f"c{family}" * 32,
            str(900 + ordinal),
            f"a{ordinal}" * 32,
        ]


def test_index_locates_eight_worker_clocks_and_four_pairs_without_pooling() -> None:
    rows = _rows()
    before = deepcopy(rows)
    index = render_index(rows)
    assert rows == before
    assert index.endswith("\n") and not index.endswith("\n\n") and "\r" not in index
    assert len(index.encode("utf-8")) <= 16 * 1024
    lines = index.splitlines()
    assert [line for line in lines if line.startswith("### ")] == [
        "### Worker receipts",
        "### Matching report bytes",
    ]
    expected = [
        "| Row | Family | Attempt | Derivative validation (s) | Request bytes | Audit bytes |",
        "| 0 | derived-matrix | original | 0 | 300 | 900 |",
        "| 1 | derived-matrix | repeat | 1.2345678901234567 | 301 | 901 |",
        "| 2 | derived-resources | original | 119.99999999999999 | 302 | 902 |",
        "| 3 | derived-resources | repeat | 4.25 | 303 | 903 |",
        "| 4 | derived-retention-costs | original | 5.5 | 304 | 904 |",
        "| 5 | derived-retention-costs | repeat | 5.5 | 305 | 905 |",
        "| 6 | derived-confirmation-report | original | 179.75 | 306 | 906 |",
        "| 7 | derived-confirmation-report | repeat | 0.0 | 307 | 907 |",
        "| Family | Original row | Repeat row | JSON bytes | Markdown bytes | "
        "Result SHA-256 | Markdown SHA-256 |",
    ]
    for pair, family in enumerate(_FAMILIES):
        result, markdown = f"d{pair}" * 32, f"c{pair}" * 32
        expected.append(
            f"| {family} | {2 * pair} | {2 * pair + 1} | {500 + pair} | {700 + pair} | "
            f"`{result}` | `{markdown}` |"
        )
    assert [line for line in lines if line.startswith("| ") and "---" not in line] == expected
    scope = " ".join(index.lower().split())
    for phrase in ("per-arm", "rss", "failed", "timeout", "unmeasured", "independent seeds"):
        assert phrase in scope


def _refuse(rows: list[_Row]) -> None:
    for render in (render_csv, render_index):
        with pytest.raises(ValueError):
            render(deepcopy(rows))


@pytest.mark.parametrize(
    ("position", "field", "bad"),
    [
        (7, "worker_path", "invented-private-field"),
        (1, "attempt", "original"),
        (0, "request_bytes", True),
        (7, "request_sha256", "b6" * 32),
        (3, "audit_sha256", "B" * 64),
        (5, "derivative_validation_elapsed_seconds", float("nan")),
        (2, "derivative_validation_elapsed_seconds", 120),
        (1, "result_bytes", 501),
        (7, "markdown_sha256", "fe" * 32),
    ],
)
def test_late_and_early_faults_prevent_either_publication(
    position: int, field: str, bad: object
) -> None:
    rows = _rows()
    rows[position][field] = bad
    _refuse(rows)


def test_matching_scope_strings_cannot_create_an_extra_column_or_heading() -> None:
    rows = _rows()
    for row in rows[-2:]:
        row["validation_scope"] = "same,unsafe|\n# new heading"
    _refuse(rows)
