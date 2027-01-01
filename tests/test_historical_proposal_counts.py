"""Inert proposal facts for a single decision at a time, after guard admission."""

from copy import deepcopy
from typing import Any

import pytest

from src.app.historical_proposal_counts import counts

_Row = dict[str, Any]
_Expected = tuple[int | None, int | None, int | None, int | None, int | None, int | None]
_COLUMNS = (
    "proposed_splits",
    "applied_splits",
    "proposed_prunes",
    "applied_prunes",
    "proposed_replay",
    "applied_replay",
)


def _sleep() -> _Row:
    return {
        "family": "sleep",
        "owner": "structure_only",
        "outcome": "accepted",
        "raw_record": {
            "outcome": "accepted",
            "proposed_split_pairs": [[2, 8]],
            "applied_split_pairs": [[2, 8]],
            "proposed_removed_prune_ids": [1],
            "applied_removed_prune_ids": [1],
            "replay_updates": 0,
        },
    }


def _schedule(attempt: bool) -> _Row:
    outcome = "accepted" if attempt else "skipped"
    owner = "periodic" if attempt else "no_sleep"
    offered = ["toy-first", "toy-second"] if attempt else []
    return {
        "family": "schedule",
        "owner": owner,
        "outcome": outcome,
        "raw_record": {
            "policy": owner,
            "outcome": outcome,
            "attempted": attempt,
            "proposed_replay_ids": offered,
            "proposed_replay_updates": 2 if attempt else 0,
            "proposed_replay_examples": 2 if attempt else 0,
            "applied_ids_by_method": {key: offered.copy() for key in ("backprop", "pc", "neutral")},
        },
    }


def _individual(owner: str, outcome: str) -> _Row:
    parent = owner == "usage_growth"
    committed = outcome == "accepted"
    split = [] if outcome == "skipped" else [[2, 8]]
    prune = [] if parent else [1]
    changes = {
        "proposed_split_pairs": split,
        "applied_split_pairs": deepcopy(split) if committed else [],
        "proposed_prune_ids": prune,
        "proposed_scheduled_prune_ids": [],
        "applied_scheduled_prune_ids": [],
        "proposed_removed_prune_ids": prune.copy(),
        "applied_removed_prune_ids": prune.copy() if committed else [],
    }
    proposed = 2 if owner == "full" else 0
    applied = proposed if committed else 0
    replay = {
        "proposed_updates": proposed,
        "proposed_examples": proposed,
        "applied_updates": applied,
        "applied_examples": applied,
    }
    raw: _Row = {
        "name": owner,
        "event": {"outcome": outcome, "changes": changes, "replay": replay},
    }
    if parent:
        raw["requested_add_count"] = len(split)
    else:
        raw["proposed_replay_ids"] = ["toy-first", "toy-second"] if proposed else []
        raw["applied_replay_ids"] = raw["proposed_replay_ids"].copy() if committed else []
    return {
        "family": "parent" if parent else "combined",
        "owner": owner,
        "outcome": outcome,
        "raw_record": raw,
    }


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (_sleep(), (1, 1, 1, 1, None, 0)),
        (_schedule(True), (None, None, None, None, 2, 2)),
        (_schedule(False), (None, None, None, None, 0, 0)),
        (_individual("full", "rolled_back"), (1, 0, 1, 0, 2, 0)),
        (_individual("usage_growth", "accepted"), (1, 1, 0, 0, 0, 0)),
        (_individual("minus_replay", "accepted"), (1, 1, 1, 1, 0, 0)),
    ],
    ids=("sleep", "matched-once", "inactive", "rolled-back", "growth", "replay-off"),
)
def test_keep_only_recorded_counts_per_decision(row: _Row, expected: _Expected) -> None:
    before = deepcopy(row)
    public = counts(row)
    assert row == before
    assert public == dict(zip(_COLUMNS, expected, strict=True))
    assert all(value is None or type(value) is int for value in public.values())


@pytest.mark.parametrize(
    "fault",
    ["bool-count", "matched-order", "retained", "wrong-removal", "id-order", "skipped-split"],
)
def test_refuse_changes_that_counts_alone_would_hide(fault: str) -> None:
    if fault == "bool-count":
        row = _schedule(False)
        row["raw_record"]["proposed_replay_updates"] = False
    elif fault == "matched-order":
        row = _schedule(True)
        row["raw_record"]["applied_ids_by_method"]["neutral"].reverse()
    elif fault == "retained":
        row = _individual("full", "rolled_back")
        row["raw_record"]["event"]["changes"]["applied_split_pairs"] = [[2, 8]]
    elif fault == "wrong-removal":
        row = _sleep()
        row["raw_record"]["applied_removed_prune_ids"] = [2]
    elif fault == "id-order":
        row = _individual("full", "accepted")
        row["raw_record"]["applied_replay_ids"].reverse()
    else:
        row = _individual("usage_growth", "skipped")
        row["raw_record"]["event"]["changes"]["proposed_split_pairs"] = [[2, 8]]
    with pytest.raises(ValueError):
        counts(row)
