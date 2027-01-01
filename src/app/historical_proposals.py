"""Bind scalar proposal and selector facts to the saved P6.12b2a decision order."""

from __future__ import annotations

from typing import Any

from src.app.historical_activity import PINS as PINS, build_view
from src.app.historical_factor_work import _decode
from src.app.historical_proposal_counts import counts
from src.app.historical_selector_counts import selectors

_Row = dict[str, Any]
ROW_COUNT = 3_650
_PUBLIC = ("owner", "family", "seed", "phase", "epoch", "outcome")
_COUNTS = (
    "proposed_splits",
    "applied_splits",
    "proposed_prunes",
    "applied_prunes",
    "proposed_replay",
    "applied_replay",
)
_CALLS = ("selector_calls_before", "selector_calls_proposed", "selector_calls_after")


def _scalars(values: _Row, fields: tuple[str, ...]) -> _Row:
    if type(values) is not dict or values.keys() != set(fields):
        raise ValueError("unexpected public proposal fields")
    for value in values.values():
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError("invalid public proposal count")
    return {key: values[key] for key in fields}


def _bind(validated: list[_Row], saved: list[_Row]) -> list[_Row]:
    if type(validated) is not list or type(saved) is not list or len(validated) != ROW_COUNT:
        raise ValueError("incomplete historical proposals")
    rows = []
    last_calls: dict[tuple[int, str], int] = {}
    for index, (public, raw) in enumerate(zip(validated, saved, strict=True)):
        result: _Row = {"index": index}
        for key in _PUBLIC:
            value = public[key]
            kind = int if key in ("seed", "epoch") else str
            if type(value) is not kind or type(raw[key]) is not kind or raw[key] != value:
                raise ValueError("historical decision identity differs")
            result[key] = value
        result.update(_scalars(counts(raw), _COUNTS))
        calls = _scalars(selectors(raw), _CALLS)
        if result["family"] == "parent":
            # Each parent arm starts at zero and carries committed calls across phases.
            key_pair = (result["seed"], result["owner"])
            prior = last_calls.get(key_pair, 0)
            if None in calls.values() or calls["selector_calls_before"] != prior:
                raise ValueError("historical parent selector continuity differs")
            last_calls[key_pair] = calls["selector_calls_after"]
        elif any(value is not None for value in calls.values()):
            raise ValueError("unexpected selector counts outside parent decisions")
        result.update(calls)
        rows.append(result)
    return rows


def build_rows(bodies: dict[str, bytes]) -> list[_Row]:
    """Keep one matched controller decision per event, separate from the replay offers."""
    # Admission binds both repeats, declarations, guards, cells, offers and owner order.
    # Retain just its decisions before opening the common bytes again in memory.
    validated = build_view(bodies)["decisions"]
    try:
        saved = _decode(bodies[next(iter(PINS))])["decisions"]
        return _bind(validated, saved)
    except (LookupError, AttributeError, TypeError, OverflowError, RecursionError):
        raise ValueError("malformed historical proposal records") from None
