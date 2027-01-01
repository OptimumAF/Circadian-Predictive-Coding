"""Public support references in zero-based register order, with ties kept intact."""

import csv
from io import StringIO
import re
from typing import Any

from scripts.derived_report_files import COUNTS
from scripts.report_support_files import POSITIONS

_COLUMNS = ("source_row", "family", "source_sha256", "documents", "targets")
# The paths.csv order differs from the family declaration order.
_REGISTER = tuple(
    family
    for family in (
        "derived-outcome-costs",
        "derived-resources",
        "derived-retention-costs",
        "derived-cost-join",
        "derived-confirmation-report",
        "derived-confirmation-activity",
        "derived-confirmation-findings",
        "derived-development-findings",
        "derived-pilot-variability",
        "derived-precision-feasibility",
        "derived-matrix",
    )
    for _ in range(COUNTS[family])
)


def _check_targets(groups: tuple[tuple[int, ...], ...]) -> None:
    if type(groups) is not tuple:
        raise ValueError("expected support digest groups")
    previous = -1
    seen: set[int] = set()
    for group in groups:
        if type(group) is not tuple or not group:
            raise ValueError("expected a nonempty group of candidate rows")
        last = -1
        for position in group:
            if (
                type(position) is not int
                or not last < position < len(_REGISTER)
                or position in seen
            ):
                raise ValueError("invalid or repeated candidate row")
            last = position
            seen.add(position)
        if group[0] <= previous:
            raise ValueError("support digest groups out of register order")
        previous = group[0]


def _check(rows: list[dict[str, Any]]) -> None:
    if type(rows) is not list or len(rows) != len(POSITIONS):
        raise ValueError("incomplete support coverage")
    for position, row in zip(POSITIONS, rows, strict=True):
        if type(row) is not dict or row.keys() != set(_COLUMNS):
            raise ValueError("unexpected support fields")
        if (
            type(row["source_row"]) is not int
            or row["source_row"] != position
            or type(row["family"]) is not str
            or row["family"] != _REGISTER[position]
            or type(row["source_sha256"]) is not str
            or not re.fullmatch("[0-9a-f]{64}", row["source_sha256"])
        ):
            raise ValueError("invalid support identity or register order")
        documents = row["documents"]
        if type(documents) is not int or documents < 1:
            raise ValueError("invalid support document count")
        if position not in (12, 16, 19, 23) and documents != 1:
            raise ValueError("expected a single JSON document")
        _check_targets(row["targets"])


def render_csv(rows: list[dict[str, Any]]) -> str:
    """A semicolon starts a new digest group. A slash separates its candidates."""
    _check(rows)
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        targets = ";".join("/".join(map(str, group)) for group in row["targets"])
        writer.writerow({**row, "targets": targets})
    return stream.getvalue()


def render_index(rows: list[dict[str, Any]]) -> str:
    """Count a matched digest once per source, even across journal entries."""
    _check(rows)
    families: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        families.setdefault(row["family"], []).append(row)
    lines = [
        "| Family | Sources | No matches | Source/digest groups | Ambiguous groups |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for family, sources in families.items():
        empty = sum(not source["targets"] for source in sources)
        groups = [group for source in sources for group in source["targets"]]
        ambiguous = sum(len(group) > 1 for group in groups)
        lines.append(f"| {family} | {len(sources)} | {empty} | {len(groups)} | {ambiguous} |")
    lines.extend(
        [
            "",
            "Use zero-based rows in `paths.csv`. Each group counts one source and one",
            "matched SHA-256 value, including self references. A slash keeps every",
            "candidate for that digest. A semicolon separates groups. An empty field",
            "means no whole lowercase digest value matched the register.",
            "",
            "A digest match alone cannot establish a file's role, execution or",
            "acceptance. Failed checks retain their status. The index excludes timeout",
            "rows 9 and 24–27 as inputs, even when result 27 appears as a candidate.",
            "",
        ]
    )
    return "\n".join(lines)
