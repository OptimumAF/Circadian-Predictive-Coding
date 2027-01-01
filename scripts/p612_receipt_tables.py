"""Render the six public P6.12 operation addresses in publication order."""

import csv
from io import StringIO
import math
import re
from typing import Any

_Row = dict[str, Any]
_COLUMNS = (
    "family",
    "attempt",
    "operation_row",
    "result_row",
    "validation_row",
    "acceptance_row",
    "handoff_row",
    "worker_seconds",
    "operation_sha256",
    "result_sha256",
)

# Zero-based paths.csv positions. Each pair shares the final three references.
_ADDRESSES = (
    ("derived-confirmation-findings", "original", 82, 81, 88, 78, 79),
    ("derived-confirmation-findings", "repeat", 85, 84, 88, 78, 79),
    ("derived-development-findings", "original", 102, 103, 89, 94, 91),
    ("derived-development-findings", "repeat", 96, 97, 89, 94, 91),
    ("derived-confirmation-activity", "original", 76, 77, 65, 68, 66),
    ("derived-confirmation-activity", "repeat", 70, 71, 65, 68, 66),
)


def _check(rows: list[_Row]) -> None:
    if type(rows) is not list or len(rows) != len(_ADDRESSES):
        raise ValueError("expected six P6.12 operation records")
    for index, (row, address) in enumerate(zip(rows, _ADDRESSES, strict=True)):
        if type(row) is not dict or row.keys() != set(_COLUMNS):
            raise ValueError("unexpected P6.12 receipt fields")
        for key, expected in zip(_COLUMNS[:7], address, strict=True):
            if type(row[key]) is not type(expected) or row[key] != expected:
                raise ValueError("P6.12 register address or attempt differs")

        seconds = row["worker_seconds"]
        if type(seconds) is not int and not (type(seconds) is float and math.isfinite(seconds)):
            raise ValueError("invalid P6.12 worker duration")
        if seconds < 0:
            raise ValueError("negative P6.12 worker duration")
        for key in ("operation_sha256", "result_sha256"):
            digest = row[key]
            if type(digest) is not str or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("invalid P6.12 digest")
        if row["attempt"] == "repeat":
            original = rows[index - 1]
            if row["operation_sha256"] == original["operation_sha256"]:
                raise ValueError("repeated P6.12 operation identity")
            if row["result_sha256"] != original["result_sha256"]:
                raise ValueError("P6.12 result identity differs within pair")


def render_csv(rows: list[_Row]) -> str:
    """Keep recorded worker precision and both public digest references."""
    _check(rows)
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def render_index(rows: list[_Row]) -> str:
    """Locate each worker and the three shared records for its result pair."""
    _check(rows)
    lines = [
        "### From operation to handoff",
        "",
        "Use the zero-based row numbers in the 190-entry `paths.csv` register.",
        "Each pair shares its validation, acceptance and handoff records.",
        "The six result files stayed unopened. Their SHA-256 values identify",
        "registered outputs. Matching repeats add no independent seeds.",
        "",
        "| Family | Attempt | Operation | Result | Validation | Acceptance | Handoff | Worker (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row[key]) for key in _COLUMNS[:8]) + " |")
    lines.extend(
        [
            "",
            "Worker seconds cover the saved derivation. Parent times and original",
            "training costs have different scopes. The failed development and activity",
            "checks remain separate, as does the earlier outcome-cost timeout.",
            "",
        ]
    )
    return "\n".join(lines)
