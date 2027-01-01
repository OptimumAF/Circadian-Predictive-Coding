"""Present public counts and parent selector snapshots from the stored decisions."""

import csv
from io import StringIO
import re
from typing import Any

_Row = dict[str, Any]
_WORK = (
    "proposed_splits",
    "applied_splits",
    "proposed_prunes",
    "applied_prunes",
    "proposed_replay",
    "applied_replay",
)
_SELECTOR = ("selector_calls_before", "selector_calls_proposed", "selector_calls_after")
_COLUMNS = ("index", "owner", "family", "seed", "phase", "epoch", "outcome", *_WORK, *_SELECTOR)
_FAMILIES = ("sleep", "schedule", "combined", "parent")
_OUTCOMES = ("accepted", "rolled_back", "skipped")


def _check(row: _Row, index: int) -> None:
    if type(row) is not dict or row.keys() != set(_COLUMNS):
        raise ValueError("unexpected proposal columns")
    for key in ("index", "seed", "epoch"):
        if type(row[key]) is not int or row[key] < 0:
            raise ValueError("expected a nonnegative decision coordinate")
    if row["index"] != index or row["seed"] == 0 or not 1 <= row["epoch"] <= 12:
        raise ValueError("invalid proposal position")
    for key, allowed in (("family", _FAMILIES), ("phase", ("a", "b")), ("outcome", _OUTCOMES)):
        if type(row[key]) is not str or row[key] not in allowed:
            raise ValueError("invalid proposal label")
    owner = row["owner"]
    if type(owner) is not str or not re.fullmatch(r"[a-z][a-z0-9_]*", owner):
        raise ValueError("invalid proposal owner")
    family, outcome = row["family"], row["outcome"]
    if family == "sleep" and (row["phase"] != "a" or row["epoch"] != 12 or outcome == "skipped"):
        raise ValueError("invalid sleep boundary")

    # Preserve the measurement boundary even for an inactive mechanism.
    missing = set(_SELECTOR) if family != "parent" else set()
    if family == "schedule":
        missing.update(_WORK[:4])
    if family == "sleep":
        missing.add("proposed_replay")
    for key in (*_WORK, *_SELECTOR):
        value = row[key]
        if key in missing:
            if value is not None:
                raise ValueError("unrecorded proposal field must stay null")
        elif type(value) is not int or value < 0:
            raise ValueError("expected a nonnegative recorded count")

    for action in ("splits", "prunes", "replay"):
        proposed = row[f"proposed_{action}"]
        applied = row[f"applied_{action}"]
        if outcome == "skipped" and proposed:
            raise ValueError("skipped decision has proposed work")
        if outcome != "accepted" and applied:
            raise ValueError("uncommitted decision has applied work")
        if proposed is not None and applied > proposed:
            raise ValueError("application exceeds the recorded proposal")


def _validate(rows: list[_Row]) -> None:
    if type(rows) is not list or not rows:
        raise ValueError("expected ordered proposal records")
    for index, row in enumerate(rows):
        _check(row, index)


def render_csv(rows: list[_Row]) -> str:
    """Make nulls visible and keep the three selector snapshots side by side."""
    _validate(rows)
    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(_COLUMNS)
    for row in rows:
        writer.writerow("null" if row[key] is None else row[key] for key in _COLUMNS)
    return output.getvalue()


def _total(rows: list[_Row], key: str) -> str:
    """Withhold any total that would treat an unavailable count as zero."""
    if any(row[key] is None for row in rows):
        return "unknown"
    return str(sum(row[key] for row in rows))


def render_index(rows: list[_Row]) -> str:
    """Group by recorded owner and outcome in order of first appearance."""
    _validate(rows)
    groups: dict[tuple[str, str, str], list[_Row]] = {}
    for row in rows:
        key = (row["family"], row["owner"], row["outcome"])
        groups.setdefault(key, []).append(row)
    lines = [
        "### Proposed and applied work",
        "",
        "Filter `proposals.csv` by family, owner and outcome. The zero-based",
        "index follows saved decision order. In sleep, combined and parent,",
        "each arm owns its decision. Three matched methods share a schedule",
        "controller's decision. Count its replay updates once.",
        "",
        "Splits count split pairs. Prunes count removed units in the proposed",
        "or applied change. Pending candidates stay outside those counts.",
        "Replay counts optimizer updates. Rolled-back replay updates still cost",
        "work. Skips bypass the guard. An accepted decision can add zero units.",
        "",
        "The CSV uses `null` for missing counts, shown here as `unknown`.",
        "Sleep lacks proposed replay counts. Schedule lacks structural counts.",
        "The 60 offers in the replay family give context only. Individual",
        "commits stay unmeasured. A recorded zero remains zero.",
        "",
        "Compare the three parent selector snapshots in one row. A rollback",
        "restores the earlier call count. Adding snapshots across decisions",
        "would count prior calls repeatedly. Other families lack this counter.",
        "",
        "| Family | Owner | Outcome | Decisions | Proposed splits | Applied splits | "
        "Proposed prunes | Applied prunes | Proposed replay | Applied replay |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (family, owner, outcome), group in groups.items():
        counts = [_total(group, key) for key in _WORK]
        fields = [family, owner, outcome, str(len(group)), *counts]
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines) + "\n"
