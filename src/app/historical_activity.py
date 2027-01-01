"""Admit the paired historical P6.12b2a records before public activity projection."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from typing import Any

from src.app.historical_activity_cells import project_cells
from src.app.historical_decisions import project_decisions
from src.app.historical_factor_work import _canonical, _decode
from src.app.historical_matrix_rows import FAMILIES

_Row = dict[str, Any]
# docs/p612-confirmation-activity.md and the original _derive_activity seals.
PINS = {
    f"p612-confirmation-activity{suffix}.result.json": (
        36_742_525,
        "8b57d61b8728a1b83f046abddd3f9a4be4e994b600744e7f82fdde43f239a24c",
    )
    for suffix in ("", "-repeat")
}
DECLARATIONS: _Row = {
    "schema_id": "p612_complete_original_confirmation_activity_v1",
    "coverage": {
        "cells": 560,
        "contexts": 60,
        "decisions": 3650,
        "replay_offers": 60,
        "guarded_attempts": 770,
        "outcomes": {"accepted": 735, "rolled_back": 35, "skipped": 2880},
    },
    "scope": {
        "all_original_skipped_and_rejected_reasons_retained": True,
        "replay_counter_only_commit_status": "unmeasured_not_inferred_from_attempts",
        "schedule_transactions": "one_neutral_controller_per_policy_with_three_matched_appliers",
        "inactive_controls": "preserve_zero_attempts_empty_proposals_and_same_state_no_benefit_inference",
        "parameter_and_work_fields": "original_scope_units_status_and_nulls_unchanged_no_per_arm_wall_or_RSS",
        "validation": "pure_whole_stored_input_binding_and_activity_projection_not_current_source_execution_proof",
    },
}

# Replay immediately follows gating in the original seed-context list.
REPLAY_SEEDS = FAMILIES["replay"][0]
_BOUNDARIES = tuple((phase, epoch) for phase in ("a", "b") for epoch in (4, 8, 12))


def _offers(rows: list[_Row]) -> list[_Row]:
    """Keep only the original offer location, never selected IDs or an inferred commit."""
    expected = (
        (index, seed, ordinal, phase, epoch)
        for index, seed in enumerate(REPLAY_SEEDS, start=len(FAMILIES["gating"][0]))
        for ordinal, (phase, epoch) in enumerate(_BOUNDARIES)
    )
    result = []
    for row, (index, seed, ordinal, phase, epoch) in zip(rows, expected, strict=True):
        pointer = (
            f"/cost_references/projection/seed_contexts/{index}"
            f"/legacy_train_context/boundaries/{ordinal}"
        )
        raw = row["raw_record"]
        if (
            row.keys() != {"family", "seed", "raw_record", "source_pointer"}
            or row["family"] != "replay"
            or type(row["seed"]) is not int
            or row["seed"] != seed
            or row["source_pointer"] != pointer
            or raw["phase"] != phase
            or type(raw["epoch"]) is not int
            or raw["epoch"] != epoch
        ):
            raise ValueError("historical replay boundary differs")
        result.append(
            {"family": "replay", "seed": seed, "ordinal": ordinal, "phase": phase, "epoch": epoch}
        )
    return result


def _project(data: _Row) -> _Row:
    lists = {"cells", "decisions", "replay_offers"}
    declarations = {key: value for key, value in data.items() if key not in lists}
    if _canonical(declarations) != _canonical(DECLARATIONS):
        raise ValueError("activity scope differs")
    coverage = data["coverage"]
    for key in lists:
        if type(data[key]) is not list or len(data[key]) != coverage[key]:
            raise ValueError("incomplete activity records")
    offers = _offers(data["replay_offers"])
    decisions = project_decisions(data)
    cells = project_cells(data)
    # Count each controller decision once, independent of matched appliers.
    outcomes = Counter(row["outcome"] for row in decisions)
    actual = {
        "cells": len(cells),
        "contexts": len({(row["family"], row["seed"]) for row in cells}),
        "decisions": len(decisions),
        "guarded_attempts": outcomes["accepted"] + outcomes["rolled_back"],
        "outcomes": dict(outcomes),
        "replay_offers": len(offers),
    }
    if _canonical(actual) != _canonical(coverage):
        raise ValueError("activity totals differ")
    return {
        "pins": {key: {"bytes": n, "sha256": digest} for key, (n, digest) in PINS.items()},
        "scope": data["scope"],
        "coverage": coverage,
        "cells": cells,
        "decisions": decisions,
        "replay_offers": offers,
    }


def build_view(bodies: dict[str, bytes]) -> _Row:
    """Check both original byte pins before decoding their common content once."""
    if type(bodies) is not dict or bodies.keys() != PINS.keys():
        raise ValueError("expected both historical activity files")
    for name, (size, digest) in PINS.items():
        raw = bodies[name]
        if type(raw) is not bytes or len(raw) != size or sha256(raw).hexdigest() != digest:
            raise ValueError("historical activity byte pin differs")
    first, second = bodies.values()
    if first != second:
        raise ValueError("historical activity repeat differs")
    try:
        return _project(_decode(first))
    except (ValueError, LookupError, TypeError, AttributeError, RecursionError, OverflowError):
        raise ValueError("invalid historical activity") from None
