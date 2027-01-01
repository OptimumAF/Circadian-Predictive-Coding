"""Render public byte addresses without including the preserved proof values."""

import csv
from io import StringIO
import re
from typing import Any

_Row = dict[str, Any]
# Physical inspection length in continual_confirmation_report_cost_binding.
_LIMIT = 112_635_395
_PARTS = ("context", "legacy_train_context", "supplemental_guards", "training_roles")
_COLUMNS = (
    "context_index",
    "family",
    "seed",
    "json_pointer",
    *(f"{part}_{field}" for part in _PARTS for field in ("offset", "length", "sha256")),
)


def _position(value: object, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError("invalid context coordinate")
    return value


def _span(row: _Row, part: str) -> tuple[int, int]:
    """Use an exclusive end for checks and convert it only for display."""
    start = _position(row[f"{part}_offset"])
    size = _position(row[f"{part}_length"], 1)
    digest = row[f"{part}_sha256"]
    if type(digest) is not str or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("invalid context digest")
    if start + size > _LIMIT:
        raise ValueError("address beyond the physical inspection")
    return start, start + size


def _check(rows: list[_Row]) -> None:
    if type(rows) is not list or not rows:
        raise ValueError("missing context addresses")
    last_seeds: dict[str, int] = {}
    previous_family = None
    previous_end = 0
    for index, row in enumerate(rows):
        if type(row) is not dict or row.keys() != set(_COLUMNS):
            raise ValueError("unexpected context fields")
        if _position(row["context_index"]) != index:
            raise ValueError("context order differs")
        pointer = row["json_pointer"]
        expected = f"/cost_references/projection/seed_contexts/{index}"
        if type(pointer) is not str or pointer != expected:
            raise ValueError("context pointer differs")
        family = row["family"]
        if type(family) is not str or not re.fullmatch(r"[a-z][a-z0-9_]*", family):
            raise ValueError("invalid context family")
        seed = _position(row["seed"])
        if family in last_seeds and (family != previous_family or seed <= last_seeds[family]):
            raise ValueError("family and seed order differs")
        last_seeds[family] = seed
        previous_family = family

        start, end = _span(row, "context")
        if start < previous_end:
            raise ValueError("overlapping or displaced contexts")
        previous_end = end
        # The enclosing braces belong to the parent. Check siblings in saved key order.
        cursor = start + 1
        for part in _PARTS[1:]:
            child, stop = _span(row, part)
            if child < cursor or stop >= end:
                raise ValueError("misplaced shared value")
            cursor = stop


def render_csv(rows: list[_Row]) -> str:
    """Write absolute offsets, lengths and SHA-256 for the four public slices."""
    _check(rows)
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _bounds(row: _Row, part: str) -> str:
    start = row[f"{part}_offset"]
    size = row[f"{part}_length"]
    return f"{start}–{start + size - 1}"


def render_index(rows: list[_Row]) -> str:
    """Give inclusive ranges in the original UTF-8 inspections, in saved order."""
    _check(rows)
    lines = [
        "### Context byte ranges",
        "",
        "Match `context_index`, family and seed in `costs.csv` and `contexts.csv`.",
        "A family shares one context across its arms for that seed. Gating and",
        "replay reuse seed labels. Keep their contexts separate.",
        "",
        "Both identical inspections use these zero-based, inclusive byte ranges.",
        "For each value, start at its absolute offset and take exactly its length",
        "in bytes. Check the saved SHA-256 against those bytes. Keep the original",
        "indentation and internal line breaks. Stop before any following comma or LF.",
        "",
        "A short span can hold an empty collection. Its size measures serialized",
        "text. Rollback work still counts. Per-arm time and peak RSS remain unknown.",
        "",
        "| Context | Family | Seed | Context bytes | Legacy training bytes | "
        "Supplemental guard bytes | Training role bytes |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        ranges = " | ".join(_bounds(row, part) for part in _PARTS)
        lines.append(f"| {row['context_index']} | {row['family']} | {row['seed']} | {ranges} |")
    return "\n".join(lines) + "\n"
