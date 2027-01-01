"""Invented parent-selector receipts at split, inactive and guard-only boundaries."""

from copy import deepcopy
from typing import Any

import pytest

from src.app.historical_selector_counts import selectors


def _parent(epoch: int, outcome: str, start: int) -> dict[str, Any]:
    add = int(epoch in (4, 8, 12, 16, 20))
    pairs = [[1, 8 + start]] if add else []
    before = {"selector": {"selection_calls": start, "opaque": "saved"}}
    proposed = deepcopy(before)
    if add:
        proposed["selector"] = {"selection_calls": start + 1, "opaque": "pending"}
    return {
        "family": "parent",
        "outcome": outcome,
        "raw_record": {
            "requested_add_count": add,
            "event": {
                "completed_epoch": epoch,
                "outcome": outcome,
                "changes": {
                    "proposed_split_pairs": pairs,
                    "applied_split_pairs": deepcopy(pairs) if outcome == "accepted" else [],
                },
            },
            "before": before,
            "proposed": proposed,
            "after": deepcopy(proposed if outcome == "accepted" else before),
        },
    }


@pytest.mark.parametrize("family", ["sleep", "schedule", "combined"])
def test_other_families_have_no_recorded_selector(family: str) -> None:
    assert selectors({"family": family, "raw_record": {}}) == {
        "selector_calls_before": None,
        "selector_calls_proposed": None,
        "selector_calls_after": None,
    }


@pytest.mark.parametrize(
    ("epoch", "outcome", "start", "offered", "retained"),
    [
        (16, "accepted", 2, 3, 3),
        (16, "rolled_back", 2, 3, 2),
        (13, "skipped", 2, 2, 2),
        (24, "accepted", 3, 3, 3),
    ],
)
def test_only_saved_counters_are_public(
    epoch: int, outcome: str, start: int, offered: int, retained: int
) -> None:
    assert selectors(_parent(epoch, outcome, start)) == {
        "selector_calls_before": start,
        "selector_calls_proposed": offered,
        "selector_calls_after": retained,
    }


def test_boolean_cannot_stand_for_one_proposed_call() -> None:
    row = _parent(4, "rolled_back", 0)
    row["raw_record"]["proposed"]["selector"]["selection_calls"] = True
    with pytest.raises(ValueError):
        selectors(row)


def test_first_split_cannot_start_with_a_consumed_opportunity() -> None:
    with pytest.raises(ValueError):
        selectors(_parent(4, "accepted", 1))


def test_rollback_cannot_erase_the_proposal() -> None:
    row = _parent(8, "rolled_back", 1)
    raw = row["raw_record"]
    raw["proposed"] = deepcopy(raw["before"])
    with pytest.raises(ValueError):
        selectors(row)


def test_rollback_restores_more_than_the_counter() -> None:
    row = _parent(12, "rolled_back", 1)
    row["raw_record"]["after"]["selector"]["opaque"] = "pending"
    with pytest.raises(ValueError):
        selectors(row)


def test_guard_only_commit_cannot_change_the_selector() -> None:
    row = _parent(24, "accepted", 3)
    raw = row["raw_record"]
    raw["proposed"]["selector"]["opaque"] = "changed"
    raw["after"] = deepcopy(raw["proposed"])
    with pytest.raises(ValueError):
        selectors(row)
