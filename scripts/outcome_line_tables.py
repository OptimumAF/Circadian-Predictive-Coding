"""Render public paired Markdown addresses for historical outcome-cost tables."""

import csv
from io import StringIO
import re
from typing import Any

_Row = dict[str, Any]
_FAMILIES = ("gating", "replay", "sleep", "schedule", "combined", "parent")
_TABLES = ("compute", "storage")
_ROLES = tuple(f"{table}_{version}" for table in _TABLES for version in ("pure", "v2"))
_FIELDS = (
    "cell_index",
    "family",
    "seed",
    "arm",
    *(f"{role}_{field}" for role in _ROLES for field in ("offset", "length", "sha256", "line")),
)
# The locator checks raw bytes. Keep one digest per equal pair within the CSV budget.
_COLUMNS = tuple(key for key in _FIELDS if not key.endswith("_v2_sha256"))


def _integer(value: object, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError("invalid outcome coordinate")
    return value


def _translation(row: _Row, table: str) -> tuple[int, int]:
    pure = f"{table}_pure"
    v2 = f"{table}_v2"
    for role in (pure, v2):
        _integer(row[f"{role}_offset"])
        _integer(row[f"{role}_length"], 1)
        _integer(row[f"{role}_line"], 1)
        digest = row[f"{role}_sha256"]
        if type(digest) is not str or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid outcome line digest")
    for field in ("length", "sha256"):
        if row[f"{pure}_{field}"] != row[f"{v2}_{field}"]:
            raise ValueError("outcome line identity differs across documents")
    added_bytes = row[f"{v2}_offset"] - row[f"{pure}_offset"]
    added_lines = row[f"{v2}_line"] - row[f"{pure}_line"]
    if added_bytes <= 0 or added_lines <= 0:
        raise ValueError("missing provenance shift")
    return added_bytes, added_lines


def _end(row: _Row, table: str) -> tuple[int, int]:
    start, line = _start(row, table)
    return start + row[f"{table}_pure_length"], line + 1


def _start(row: _Row, table: str) -> tuple[int, int]:
    return row[f"{table}_pure_offset"], row[f"{table}_pure_line"]


def _require_order(last: _Row, first: _Row, earlier: str, later: str) -> None:
    end_byte, end_line = _end(last, earlier)
    next_byte, next_line = _start(first, later)
    if next_byte < end_byte or next_line < end_line:
        raise ValueError("overlapping outcome tables")


def _groups(rows: list[_Row]) -> dict[str, list[_Row]]:
    if type(rows) is not list or not rows:
        raise ValueError("missing outcome lines")
    groups: dict[str, list[_Row]] = {}
    cells: set[tuple[str, int, str]] = set()
    shift = None
    for index, row in enumerate(rows):
        if type(row) is not dict or row.keys() != set(_FIELDS):
            raise ValueError("unexpected outcome fields")
        if _integer(row["cell_index"]) != index:
            raise ValueError("outcome index differs")
        family, arm = row["family"], row["arm"]
        if type(family) is not str or family not in _FAMILIES:
            raise ValueError("unknown outcome family")
        if type(arm) is not str or not re.fullmatch(r"[a-z][a-z0-9_]*", arm):
            raise ValueError("invalid outcome arm")
        cell = family, _integer(row["seed"]), arm
        if cell in cells:
            raise ValueError("duplicate outcome cell")
        cells.add(cell)

        # One provenance insertion shifts every address. Checking adjacency in
        # the pure document therefore also checks it in the v2 document.
        for table in _TABLES:
            current = _translation(row, table)
            if shift is None:
                shift = current
            elif current != shift:
                raise ValueError("inconsistent outcome address shift")
        if index and rows[index - 1]["family"] != family:
            if family in groups:
                raise ValueError("split outcome family")
            _require_order(rows[index - 1], row, "storage", "compute")
        elif index:
            for table in _TABLES:
                if _end(rows[index - 1], table) != _start(row, table):
                    raise ValueError("noncontiguous outcome lines")
        groups.setdefault(family, []).append(row)

    if tuple(groups) != tuple(family for family in _FAMILIES if family in groups):
        raise ValueError("outcome families out of order")
    for group in groups.values():
        _require_order(group[-1], group[0], "compute", "storage")
    return groups


def render_csv(rows: list[_Row]) -> str:
    """Export both physical addresses and one SHA-256 per table per cell."""
    _groups(rows)
    stream = StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(_COLUMNS)
    writer.writerows([row[field] for field in _COLUMNS] for row in rows)
    return stream.getvalue()


def render_index(rows: list[_Row]) -> str:
    """Show inclusive cell indices and physical data lines in publication order."""
    groups = _groups(rows)
    lines = [
        "### Compute and storage by family",
        "",
        "Cell indices are zero-based. Physical lines are one-based. All ranges include",
        "both endpoints. Each cell has a compute row and a storage row in each document.",
        "Read each document at its own zero-based byte offset in rows.csv.",
        "",
        "Lengths count bytes including LF. Each pure SHA-256 covers the identical",
        "line in both documents, including LF. The added provenance shifts addresses",
        "in v2. The timeout remains a failed attempt. Repeats add no independent seeds.",
        "",
        "The two undefined retention ratios retain their reasons. Original uncertainty",
        "and eligibility limits still apply. Per-arm time and peak RSS remain unmeasured.",
        "",
        "| Family | Cells | Compute pure | Compute v2 | Storage pure | Storage v2 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    fields = ("cell_index", *(f"{role}_line" for role in _ROLES))
    for family, group in groups.items():
        spans = " | ".join(f"{group[0][field]}–{group[-1][field]}" for field in fields)
        lines.append(f"| {family} | {spans} |")
    return "\n".join(lines) + "\n"
