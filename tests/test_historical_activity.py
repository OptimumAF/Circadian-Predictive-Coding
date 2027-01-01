"""Paired byte gates and offer-only projection on small, invented declarations."""

from copy import deepcopy
from hashlib import sha256
import json
from typing import Any

import pytest

from src.app import historical_activity as activity

Row = dict[str, Any]
FIRST = "p612-confirmation-activity.result.json"
REPEAT = "p612-confirmation-activity-repeat.result.json"
PRIVATE = "invented_private_marker"
OUTCOMES = ("accepted", "rolled_back", "skipped")
SLOTS = (("a", 4), ("a", 8), ("a", 12), ("b", 4), ("b", 8), ("b", 12))


def _pin(raw: bytes) -> tuple[int, str]:
    assert 0 < len(raw) <= 48 * 1024
    return len(raw), sha256(raw).hexdigest()


def _bind(monkeypatch, body: Row) -> dict[str, bytes]:
    raw = json.dumps(body, allow_nan=False, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    monkeypatch.setattr(activity, "PINS", dict.fromkeys((FIRST, REPEAT), _pin(raw)))
    return {FIRST: raw, REPEAT: raw}


def test_published_pair_and_original_denominators_are_frozen():
    pin = (36_742_525, "8b57d61b8728a1b83f046abddd3f9a4be4e994b600744e7f82fdde43f239a24c")
    assert activity.PINS == {FIRST: pin, REPEAT: pin}
    assert activity.DECLARATIONS["coverage"] == {
        "cells": 560,
        "contexts": 60,
        "decisions": 3650,
        "replay_offers": 60,
        "guarded_attempts": 770,
        "outcomes": {"accepted": 735, "rolled_back": 35, "skipped": 2880},
    }
    assert activity.REPLAY_SEEDS == (101, 103, 107, 109, 113, 127, 131, 137, 139, 149)


@pytest.fixture
def declaration(monkeypatch) -> Row:
    coverage = {
        "cells": 1,
        "contexts": 1,
        "decisions": 3,
        "guarded_attempts": 2,
        "replay_offers": 6,
        "outcomes": {"accepted": 1, "rolled_back": 1, "skipped": 1},
    }
    monkeypatch.setitem(activity.DECLARATIONS, "coverage", coverage)
    monkeypatch.setattr(activity, "REPLAY_SEEDS", (101,))
    return {
        **deepcopy(activity.DECLARATIONS),
        "cells": [{"family": "replay", "seed": 101, "arm": "example", "method_record": PRIVATE}],
        "decisions": [{"outcome": outcome, "source_pointer": PRIVATE} for outcome in OUTCOMES],
        "replay_offers": [
            {
                "family": "replay",
                "seed": 101,
                "source_pointer": f"/cost_references/projection/seed_contexts/10/legacy_train_context/boundaries/{ordinal}",
                "raw_record": {
                    "phase": phase,
                    "epoch": epoch,
                    "sample_ids": [PRIVATE],
                    "proposed_updates": PRIVATE,
                },
            }
            for ordinal, (phase, epoch) in enumerate(SLOTS)
        ],
    }


@pytest.fixture
def received(monkeypatch):
    calls: dict[str, list[Row]] = {"cells": [], "decisions": []}

    def cells(body):
        calls["cells"].append(body)
        return [{"family": "replay", "seed": 101, "arm": "example"}]

    def decisions(body):
        calls["decisions"].append(body)
        return [{"outcome": outcome} for outcome in OUTCOMES]

    monkeypatch.setattr(activity, "project_cells", cells)
    monkeypatch.setattr(activity, "project_decisions", decisions)
    return calls


def test_preserve_each_boundary_without_promoting_an_offer_to_a_commit(
    monkeypatch, declaration, received
):
    bodies = _bind(monkeypatch, declaration)
    view = activity.build_view(bodies)
    assert received == {"cells": [declaration], "decisions": [declaration]}
    assert set(view) == {"pins", "scope", "coverage", "cells", "decisions", "replay_offers"}
    assert view["pins"] == {
        name: {"bytes": len(raw), "sha256": sha256(raw).hexdigest()} for name, raw in bodies.items()
    }
    assert view["coverage"] == declaration["coverage"]
    assert view["cells"] == [{"family": "replay", "seed": 101, "arm": "example"}]
    assert view["decisions"] == [{"outcome": outcome} for outcome in OUTCOMES]
    assert view["replay_offers"] == [
        {"family": "replay", "seed": 101, "ordinal": i, "phase": phase, "epoch": epoch}
        for i, (phase, epoch) in enumerate(SLOTS)
    ]
    scope = view["scope"]
    assert scope["all_original_skipped_and_rejected_reasons_retained"] is True
    assert scope["replay_counter_only_commit_status"] == "unmeasured_not_inferred_from_attempts"
    for name, value in declaration["scope"].items():
        assert scope[name] == value
    public = json.dumps(view, allow_nan=False)
    for hidden in (
        PRIVATE,
        "raw_record",
        "source_pointer",
        "sample_ids",
        "proposed_updates",
        "method_record",
    ):
        assert hidden not in public


@pytest.mark.parametrize("fault", ["missing", "size", "digest", "rebound_repeat"])
def test_no_processing_until_both_whole_pins_and_repeat_identity_match(
    monkeypatch, declaration, received, fault
):
    bodies = _bind(monkeypatch, declaration)
    if fault == "missing":
        del bodies[REPEAT]
    elif fault == "size":
        bodies[REPEAT] = bodies[REPEAT][:-1]
    elif fault == "digest":
        bodies[REPEAT] = b"!" + bodies[REPEAT][1:]
    else:
        bodies[REPEAT] += b" "
        activity.PINS[REPEAT] = _pin(bodies[REPEAT])
    monkeypatch.setattr(activity, "_decode", lambda raw: pytest.fail("premature decode"))
    with pytest.raises(ValueError):
        activity.build_view(bodies)
    assert received == {"cells": [], "decisions": []}


@pytest.mark.parametrize("raw", [b'{"k":{"x":0,"x":0}}', b'{"k":1e9999}'])
def test_reject_duplicate_nested_fields_and_exponent_overflow(raw):
    with pytest.raises(ValueError):
        activity._decode(raw)


@pytest.mark.parametrize(
    "fault",
    [
        "invent_commit",
        "guard_count",
        "projected_outcomes",
        "noninteger_seed",
        "pointer",
        "order",
    ],
)
def test_rebinding_both_inputs_does_not_repair_role_order_or_counter_drift(
    monkeypatch, declaration, received, fault
):
    offers = declaration["replay_offers"]
    if fault == "invent_commit":
        declaration["scope"]["replay_counter_only_commit_status"] = "all_offers_committed"
    elif fault == "guard_count":
        declaration["coverage"]["guarded_attempts"] = 3
    elif fault == "projected_outcomes":
        monkeypatch.setattr(
            activity,
            "project_decisions",
            lambda body: [{"outcome": "accepted"}, {"outcome": "accepted"}, {"outcome": "skipped"}],
        )
    elif fault == "noninteger_seed":
        # Numeric equality alone cannot authorize role substitution.
        offers[-1]["seed"] = 101.0
    elif fault == "pointer":
        offers[-1]["source_pointer"] = offers[0]["source_pointer"]
    elif fault == "order":
        # Keep the sixth pointer and epoch intact while moving the recorded phase.
        offers[-1]["raw_record"]["phase"] = "a"
    else:
        pytest.fail(f"unknown fixture fault {fault}")
    bodies = _bind(monkeypatch, declaration)
    with pytest.raises(ValueError):
        activity.build_view(bodies)
