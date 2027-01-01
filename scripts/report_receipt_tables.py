"""Render eight saved publication receipts without exposing worker or reader internals."""

import csv
from io import StringIO
import re
from typing import Any

_Row = dict[str, Any]
_BUDGETS = {
    "derived-matrix": 180,
    "derived-resources": 120,
    "derived-retention-costs": 180,
    "derived-confirmation-report": 180,
}
_ELAPSED = "derivative_validation_elapsed_seconds"
_PARTS = ("request", "result", "markdown", "audit")
_COLUMNS = (
    "family",
    "attempt",
    "protocol_id",
    "validation_scope",
    "source_map_sha256",
    _ELAPSED,
    *(f"{part}_{field}" for part in _PARTS for field in ("bytes", "sha256")),
)
_COMMON = (
    "protocol_id",
    "validation_scope",
    "source_map_sha256",
    "result_bytes",
    "result_sha256",
    "markdown_bytes",
    "markdown_sha256",
)


def _check(row: _Row, family: str, attempt: str) -> None:
    if type(row) is not dict or row.keys() != set(_COLUMNS):
        raise ValueError("unexpected public receipt fields")
    if (
        type(row["family"]) is not str
        or row["family"] != family
        or type(row["attempt"]) is not str
        or row["attempt"] != attempt
    ):
        raise ValueError("publication order differs")
    for key in ("protocol_id", "validation_scope"):
        if type(row[key]) is not str or not re.fullmatch(r"[A-Za-z0-9_]+", row[key]):
            raise ValueError("invalid publication label")

    elapsed = row[_ELAPSED]
    if type(elapsed) not in (int, float) or not 0 <= elapsed < _BUDGETS[family]:
        raise ValueError("invalid derivative validation duration")
    for part in _PARTS:
        size = row[f"{part}_bytes"]
        if type(size) is not int or size <= 0:
            raise ValueError("invalid receipt byte count")
    for key in ("source_map_sha256", *(f"{part}_sha256" for part in _PARTS)):
        if type(row[key]) is not str or not re.fullmatch(r"[0-9a-f]{64}", row[key]):
            raise ValueError("invalid publication digest")


def _pairs(rows: list[_Row]) -> list[tuple[_Row, _Row]]:
    """Keep request and audit evidence separate even when both public files match."""
    if type(rows) is not list or len(rows) != 2 * len(_BUDGETS):
        raise ValueError("expected both publications for every report")
    pairs = []
    for position, family in enumerate(_BUDGETS):
        original, repeat = rows[2 * position : 2 * position + 2]
        _check(original, family, "original")
        _check(repeat, family, "repeat")
        if any(original[key] != repeat[key] for key in _COMMON):
            raise ValueError("report bodies or bindings disagree")
        for key in ("request_sha256", "audit_sha256"):
            if original[key] == repeat[key]:
                raise ValueError("the second publication needs its own request and audit")
        pairs.append((original, repeat))
    return pairs


def render_csv(rows: list[_Row]) -> str:
    """Preserve each recorded time and all four byte identities in fixed column order."""
    _pairs(rows)
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def render_index(rows: list[_Row]) -> str:
    """Separate the duration of a publication from the identity of its output."""
    pairs = _pairs(rows)
    lines = [
        "### Worker receipts",
        "",
        "Rows count from zero in `receipts.csv`, excluding its header. Match the",
        "family and attempt before comparing the request and audit digests.",
        "Each repeat has its own request and completion record.",
        "",
        "| Row | Family | Attempt | Derivative validation (s) | Request bytes | Audit bytes |",
        "| ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for index, row in enumerate(rows):
        lines.append(
            f"| {index} | {row['family']} | {row['attempt']} | {row[_ELAPSED]} "
            f"| {row['request_bytes']} | {row['audit_bytes']} |"
        )
    lines.extend(
        [
            "",
            "Each audit records derivative validation time in seconds. Its clock",
            "starts before the worker creates the request. It includes report",
            "publication through the JSON and Markdown writes. The worker records",
            "the time before writing the audit and checking final file bindings.",
            "",
            "Keep independent readback times and parent wall times separate.",
            "Training and scoring took place earlier. Per-arm elapsed time, peak",
            "RSS and isolated guard duration remain unmeasured.",
            "",
            "### Matching report bytes",
            "",
            "The original and repeat have matching byte counts and SHA-256 digests",
            "for both public outputs within each family. Compare the JSON and",
            "Markdown identities separately. Repeats add no independent seeds.",
            "",
            "| Family | Original row | Repeat row | JSON bytes | Markdown bytes | "
            "Result SHA-256 | Markdown SHA-256 |",
            "| --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for pair, (original, _) in enumerate(pairs):
        first = 2 * pair
        lines.append(
            f"| {original['family']} | {first} | {first + 1} | {original['result_bytes']} "
            f"| {original['markdown_bytes']} | `{original['result_sha256']}` "
            f"| `{original['markdown_sha256']}` |"
        )
    lines.extend(
        [
            "",
            "The resource inventory reconstructed saved records. Its receipt",
            "establishes no new measurements. Each scope in the CSV belongs to",
            "the original publication. A byte check grants no new reader authority.",
            "",
            "The matrix leaves B after A unmeasured. A zero starting score made",
            "two retention ratios undefined. Checkpoint storage and sampled RSS",
            "have different scopes. Eleven primary statements had no eligible",
            "interval. No new scientific conclusions follow from equal bytes.",
            "",
            "Keep earlier failed checks and the separate outcome-cost timeout",
            "on record. These receipts cannot establish their terminal counters.",
            "The original publication and independent readback gates retain their",
            "separate authority.",
        ]
    )
    return "\n".join(lines) + "\n"
