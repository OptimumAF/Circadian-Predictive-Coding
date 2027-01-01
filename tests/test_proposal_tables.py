"""Invented scalar decisions only. The two public tables never need raw receipts."""

from copy import deepcopy
from typing import Any

import pytest

from scripts.proposal_tables import render_csv, render_index

_Row = dict[str, Any]


def _rows() -> list[_Row]:
    # Deliberately unlike CSV column order. The two equal rollback snapshots
    # surround other decisions, so summing snapshots would double-count calls.
    boundary: _Row = {
        "family": "sleep",
        "owner": "structure_only",
        "index": 0,
        "seed": 151,
        "phase": "a",
        "epoch": 12,
        "outcome": "rolled_back",
        "proposed_splits": 1,
        "applied_splits": 0,
        "proposed_prunes": 1,
        "applied_prunes": 0,
        "proposed_replay": None,
        "applied_replay": 0,
        "selector_calls_before": None,
        "selector_calls_proposed": None,
        "selector_calls_after": None,
    }
    controller = dict(
        boundary,
        index=1,
        family="schedule",
        owner="periodic",
        seed=199,
        epoch=4,
        outcome="accepted",
        proposed_splits=None,
        applied_splits=None,
        proposed_prunes=None,
        applied_prunes=None,
        proposed_replay=2,
        applied_replay=2,
    )
    combined = dict(
        boundary,
        index=2,
        family="combined",
        owner="full",
        seed=277,
        epoch=4,
        outcome="accepted",
        applied_splits=1,
        applied_prunes=1,
        proposed_replay=2,
        applied_replay=2,
    )
    retained = dict(
        boundary,
        index=3,
        family="parent",
        owner="usage_growth",
        seed=359,
        epoch=4,
        outcome="accepted",
        applied_splits=1,
        proposed_prunes=0,
        proposed_replay=0,
        selector_calls_before=0,
        selector_calls_proposed=1,
        selector_calls_after=1,
    )
    next_split = dict(
        retained,
        index=4,
        epoch=8,
        selector_calls_before=1,
        selector_calls_proposed=2,
        selector_calls_after=2,
    )
    rollback = dict(
        next_split,
        index=5,
        epoch=12,
        outcome="rolled_back",
        applied_splits=0,
        selector_calls_before=2,
        selector_calls_proposed=3,
    )
    peer = dict(retained, index=6, epoch=12, owner="scheduled_growth")
    idle = dict(
        rollback,
        index=7,
        phase="b",
        epoch=1,
        outcome="skipped",
        proposed_splits=0,
        selector_calls_proposed=2,
    )
    retry = dict(rollback, index=8, phase="b", epoch=4)
    return [boundary, controller, combined, retained, next_split, rollback, peer, idle, retry]


def test_csv_preserves_unrecorded_counts_zero_work_and_all_selector_snapshots() -> None:
    rows = _rows()
    before = deepcopy(rows)
    csv = render_csv(rows)
    assert rows == before
    assert csv == (
        "index,owner,family,seed,phase,epoch,outcome,proposed_splits,applied_splits,"
        "proposed_prunes,applied_prunes,proposed_replay,applied_replay,"
        "selector_calls_before,selector_calls_proposed,selector_calls_after\n"
        "0,structure_only,sleep,151,a,12,rolled_back,1,0,1,0,null,0,null,null,null\n"
        "1,periodic,schedule,199,a,4,accepted,null,null,null,null,2,2,null,null,null\n"
        "2,full,combined,277,a,4,accepted,1,1,1,1,2,2,null,null,null\n"
        "3,usage_growth,parent,359,a,4,accepted,1,1,0,0,0,0,0,1,1\n"
        "4,usage_growth,parent,359,a,8,accepted,1,1,0,0,0,0,1,2,2\n"
        "5,usage_growth,parent,359,a,12,rolled_back,1,0,0,0,0,0,2,3,2\n"
        "6,scheduled_growth,parent,359,a,12,accepted,1,1,0,0,0,0,0,1,1\n"
        "7,usage_growth,parent,359,b,1,skipped,0,0,0,0,0,0,2,2,2\n"
        "8,usage_growth,parent,359,b,4,rolled_back,1,0,0,0,0,0,2,3,2\n"
    )


def test_index_groups_nonadjacent_rejections_without_counting_offers_or_selector_state() -> None:
    rows = _rows()
    before = deepcopy(rows)
    index = render_index(rows)
    assert rows == before
    assert index.startswith("### Proposed and applied work\n")
    assert index.endswith("\n") and not index.endswith("\n\n") and "\r" not in index
    lines = index.splitlines()
    assert [line for line in lines if line.startswith("| ") and "---" not in line] == [
        "| Family | Owner | Outcome | Decisions | Proposed splits | Applied splits | "
        "Proposed prunes | Applied prunes | Proposed replay | Applied replay |",
        "| sleep | structure_only | rolled_back | 1 | 1 | 0 | 1 | 0 | unknown | 0 |",
        "| schedule | periodic | accepted | 1 | unknown | unknown | unknown | unknown | 2 | 2 |",
        "| combined | full | accepted | 1 | 1 | 1 | 1 | 1 | 2 | 2 |",
        "| parent | usage_growth | accepted | 2 | 2 | 2 | 0 | 0 | 0 | 0 |",
        "| parent | usage_growth | rolled_back | 2 | 2 | 0 | 0 | 0 | 0 | 0 |",
        "| parent | scheduled_growth | accepted | 1 | 1 | 1 | 0 | 0 | 0 | 0 |",
        "| parent | usage_growth | skipped | 1 | 0 | 0 | 0 | 0 | 0 | 0 |",
    ]
    scope = " ".join(index.lower().split())
    for phrase in ("split pairs", "removed units", "replay updates", "60 offers", "selector"):
        assert phrase in scope


@pytest.mark.parametrize(
    ("position", "field", "bad"),
    [
        (8, "index", 7),
        (0, "index", False),
        (4, "owner", "unsafe|\n# title"),
        (6, "private_selector_state", {"private": "invented"}),
        (0, "proposed_replay", 0),
        (1, "applied_prunes", 0),
        (2, "selector_calls_before", 0),
        (5, "selector_calls_proposed", None),
        (7, "proposed_splits", 1),
        (8, "applied_splits", 1),
    ],
)
def test_both_outputs_refuse_ambiguous_order_scope_or_work(
    position: int, field: str, bad: object
) -> None:
    rows = _rows()
    rows[position][field] = bad
    for render in (render_csv, render_index):
        with pytest.raises(ValueError):
            render(deepcopy(rows))
