"""Invented worker clocks and digests for the six public receipt references."""

from copy import deepcopy
from typing import Any

import pytest

from scripts.p612_receipt_tables import render_csv, render_index

_REFERENCES = (
    ("derived-confirmation-findings", "original", 82, 81, 88, 78, 79, 0),
    ("derived-confirmation-findings", "repeat", 85, 84, 88, 78, 79, -0.0),
    ("derived-development-findings", "original", 102, 103, 89, 94, 91, 0.125),
    ("derived-development-findings", "repeat", 96, 97, 89, 94, 91, 1.2345678901234567),
    ("derived-confirmation-activity", "original", 76, 77, 65, 68, 66, 2),
    ("derived-confirmation-activity", "repeat", 70, 71, 65, 68, 66, 1e-07),
)
_HEADER = (
    "family,attempt,operation_row,result_row,validation_row,acceptance_row,handoff_row,"
    "worker_seconds,operation_sha256,result_sha256"
)


def _rows() -> list[dict[str, Any]]:
    rows = []
    for index, reference in enumerate(_REFERENCES):
        values = (*reference, str(index + 1) * 64, "abc"[index // 2] * 64)
        rows.append(dict(zip(_HEADER.split(","), values, strict=True)))
    return rows


def test_csv_binds_both_result_positions_and_distinct_operations() -> None:
    rows = _rows()
    before = deepcopy(rows)
    expected = [_HEADER]
    for index, reference in enumerate(_REFERENCES):
        cells = [*map(str, reference), str(index + 1) * 64, "abc"[index // 2] * 64]
        expected.append(",".join(cells))
    assert render_csv(rows) == "\n".join(expected) + "\n"
    assert rows == before


def test_index_keeps_six_references_with_clock_and_coverage_limits() -> None:
    text = render_index(_rows())
    assert text.endswith("\n") and not text.endswith("\n\n") and "\r" not in text
    for phrase in ("zero-based", "unopened", "failed", "timeout", "worker", "independent seeds"):
        assert phrase in text.lower()
    header = (
        "| Family | Attempt | Operation | Result | Validation | Acceptance | Handoff | Worker (s) |"
    )
    assert header in text.splitlines()
    assert [line for line in text.splitlines() if line.startswith("| derived-")] == [
        "| " + " | ".join(map(str, reference)) + " |" for reference in _REFERENCES
    ]


@pytest.mark.parametrize(
    ("index", "field", "value"),
    [
        (0, "family", "derived-confirmation-findings\n| injected"),
        (1, "internal", "invented"),
        (2, "operation_row", 102.0),
        (3, "result_row", 103),
        (4, "worker_seconds", True),
        (5, "worker_seconds", -0.1),
        (0, "worker_seconds", float("nan")),
        (1, "operation_sha256", "A" * 64),
        (3, "operation_sha256", "3" * 64),
        (5, "result_sha256", "d" * 64),
    ],
)
def test_both_formats_reject_invalid_links_or_worker_fields(
    index: int, field: str, value: object
) -> None:
    rows = _rows()
    rows[index][field] = value
    for render in (render_csv, render_index):
        with pytest.raises(ValueError):
            render(deepcopy(rows))
