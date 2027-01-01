"""Render the public P6.11 cost cells in publication order."""

import csv
from io import StringIO
import re
from typing import Any

_COLUMNS = (
    "cell_index",
    "context_index",
    "family",
    "seed",
    "arm",
    "wake_updates",
    "applied_replay_updates",
    "rejected_executed_replay_updates",
    "executed_optimizer_updates",
    "width_initial",
    "parameters_initial",
    "width_after_a",
    "parameters_after_a",
    "width_after_b",
    "parameters_after_b",
)
_Row = dict[str, Any]


def _check_row(row: _Row, cell: int) -> None:
    # Never rely on CSV quoting to make spreadsheet formulas or markup safe.
    if type(row) is not dict or row.keys() != set(_COLUMNS):
        raise ValueError("expected exactly the public cost columns")
    for key, value in row.items():
        if key in ("family", "arm"):
            if type(value) is not str or not re.fullmatch(r"[a-z][a-z0-9_]*", value):
                raise ValueError("unsafe cost label")
        elif type(value) is not int or value < 0:
            raise ValueError("expected a nonnegative integer")
    if row["cell_index"] != cell:
        raise ValueError("cost cells must retain their zero-based addresses")


def _groups(rows: list[_Row]) -> dict[tuple[str, str], list[_Row]]:
    """Check that the index can address each CSV row using a constant stride."""
    if not rows:
        raise ValueError("empty cost index")
    groups: dict[tuple[str, str], list[_Row]] = {}
    contexts: dict[tuple[str, int], int] = {}
    for cell, row in enumerate(rows):
        _check_row(row, cell)
        family = row["family"]
        context = contexts.setdefault((family, row["seed"]), len(contexts))
        if row["context_index"] != context:
            raise ValueError("inconsistent cost context")
        groups.setdefault((family, row["arm"]), []).append(row)

    for (family, _), entries in groups.items():
        seeds = [seed for name, seed in contexts if name == family]
        if len(seeds) < 2 or [row["seed"] for row in entries] != seeds:
            raise ValueError("inconsistent arm seed order")
        cells = [row["cell_index"] for row in entries]
        stride = cells[1] - cells[0]
        if cells != [cells[0] + i * stride for i in range(len(seeds))]:
            raise ValueError("irregular arm stride")
    return groups


def render_csv(rows: list[_Row]) -> str:
    """Write integer values and safe labels with a single LF per record."""
    _groups(rows)
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def render_index(rows: list[_Row]) -> str:
    """Index each family and arm by first appearance, preserving seed labels."""
    lines = [
        "| Family | Arm | First cell | Stride | Seeds in order | Rejected replay seeds |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    for (family, arm), entries in _groups(rows).items():
        first = entries[0]["cell_index"]
        stride = entries[1]["cell_index"] - first
        seeds = ", ".join(str(row["seed"]) for row in entries)
        rejected = ", ".join(
            str(row["seed"]) for row in entries if row["rejected_executed_replay_updates"]
        )
        lines.append(
            f"| `{family}` | `{arm}` | {first} | {stride} | {seeds} | {rejected or 'none'} |"
        )
    return "\n".join(lines) + "\n"
