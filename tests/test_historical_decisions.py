"""Invented confirmation decisions and private fields, with no artifact access."""

from copy import deepcopy
from typing import Any

import pytest

import src.app.historical_decisions as decisions

Record = dict[str, Any]
INDIVIDUAL = "individual_guarded_transaction"
CONTROLLER = "neutral_controller_with_three_matched_appliers_not_three_independent_transactions"
BOUNDARY = "individual_a_boundary_guarded_transaction"
ROOT = "/cost_references/projection"
SECRET = "not-for-the-public-sidecar"


def _sleep() -> Record:
    return {
        "family": "sleep",
        "seed": 151,
        "owner": "structure_only",
        "owner_scope": BOUNDARY,
        "phase": "a",
        "epoch": 12,
        "outcome": "accepted",
        "reason": "original_outcome_no_separate_reason_field",
        "trigger_reason": "fixed_original_a_boundary",
        "raw_record": {
            "outcome": "accepted",
            "guard_pre_accuracy": 0.25,
            "guard_post_accuracy": 0.75,
            "proposed_split_pairs": [SECRET],
        },
        "source_pointer": f"{ROOT}/cells/3/method_facts/sleep",
    }


def _policy(owner: str, accepted: bool) -> Record:
    return {
        "policy": owner,
        "outcome": "accepted" if accepted else "skipped",
        "reason": "guard_accepted" if accepted else "schedule_not_due",
        "trigger_reason": "periodic" if accepted else "not_due",
        "attempted": accepted,
        "guard_pre_accuracy": 0.5 if accepted else None,
        "guard_post_accuracy": 0.5 if accepted else None,
        "proposed_replay_ids": [SECRET] if accepted else [],
        "applied_ids_by_method": {
            method: [SECRET] if accepted else [] for method in ("backprop", "pc", "neutral")
        },
    }


def _event(owner: str, outcome: str, turn: int) -> Record:
    guards: dict[str, Any] = {
        "accepted": {
            "pre_accuracy": 0.25,
            "post_accuracy": 0.75,
            "delta": -0.5,
            "tolerance": 0.0,
            "role_hash": SECRET,
            "examples_scored": 48 if turn < 12 else 24,
        },
        "rolled_back": {
            "pre_accuracy": 0.75,
            "post_accuracy": 0.5,
            "delta": 0.25,
            "tolerance": 0.0,
            "role_hash": SECRET,
            "examples_scored": 48 if turn < 12 else 24,
        },
        "skipped": None,
    }
    return {
        "name": owner,
        "event": {
            "outcome": outcome,
            "reason": {
                "accepted": "guard_accepted",
                "rolled_back": "guard_rejected",
                "skipped": "schedule_not_due",
            }[outcome],
            "trigger_reason": "not_due" if outcome == "skipped" else "periodic",
            "guard": guards[outcome],
            "completed_epoch": turn + 1,
            "before_width": 8,
            "final_width": 8,
            "changes": {
                "applied_split_pairs": [],
                "applied_removed_prune_ids": [],
                "applied_scheduled_prune_ids": [],
            },
            "replay": {
                "proposed_updates": 0 if outcome == "skipped" else 2,
                "applied_updates": 2 if outcome == "accepted" else 0,
            },
        },
    }


FAMILIES = {
    "sleep": ((151,), ("backprop_8", "pc_8", "neutral_sham", "structure_only", "homeostasis_only")),
    "schedule": ((199,), ("neutral_periodic", "neutral_adaptive", "neutral_no_sleep")),
    "combined": ((277,), ("full",)),
    "parent": ((359,), ("usage_growth",)),
}


def _opportunity(family: str, seed: int, index: int, turn: int, slot: int, owner: str) -> Record:
    controller = family == "schedule"
    due = turn in (3, 7, 11, 15, 19, 23)
    if controller:
        raw = _policy(owner, due and owner == "periodic")
        event = raw
    else:
        outcome = "skipped"
        if due:
            outcome = "accepted" if family == "combined" else "rolled_back"
        raw = _event(owner, outcome, turn)
        event = raw["event"]
    origin = f"{ROOT}/seed_contexts/{index}/legacy_train_context/opportunities/{turn}"
    return {
        "family": family,
        "seed": seed,
        "owner": owner,
        "owner_scope": CONTROLLER if controller else INDIVIDUAL,
        "phase": "a" if turn < 12 else "b",
        "epoch": turn % 12 + 1,
        "outcome": event["outcome"],
        "reason": event["reason"],
        "trigger_reason": event["trigger_reason"],
        "raw_record": raw,
        "source_pointer": f"{origin}/decisions/{slot}",
    }


def _fixture(monkeypatch: pytest.MonkeyPatch) -> Record:
    monkeypatch.setattr(decisions, "FAMILIES", FAMILIES)
    sleep = _sleep()
    cells = [
        {
            "family": "sleep",
            "seed": 151,
            "arm": arm,
            "original_method_facts": {
                "sleep": deepcopy(sleep["raw_record"]) if arm == "structure_only" else None
            },
        }
        for arm in FAMILIES["sleep"][1]
    ]
    records = [sleep]
    for index, (family, seed, owners) in enumerate(
        (
            ("schedule", 199, ("periodic", "adaptive", "no_sleep")),
            ("combined", 277, ("full",)),
            ("parent", 359, ("usage_growth",)),
        ),
        start=1,
    ):
        for turn in range(24):
            for slot, owner in enumerate(owners):
                records.append(_opportunity(family, seed, index, turn, slot, owner))
    return {"decisions": records, "cells": cells}


def test_original_owner_order_and_recorded_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    data = _fixture(monkeypatch)
    result = decisions.project_decisions(data)
    assert len(result) == 121
    assert result[0] == {
        "family": "sleep",
        "seed": 151,
        "owner": "structure_only",
        "owner_scope": BOUNDARY,
        "phase": "a",
        "epoch": 12,
        "outcome": "accepted",
        "reason": "original_outcome_no_separate_reason_field",
        "trigger_reason": "fixed_original_a_boundary",
        "guard": {"pre_accuracy": 0.25, "post_accuracy": 0.75},
    }
    assert [row["owner"] for row in result[1:4]] == ["periodic", "adaptive", "no_sleep"]
    assert result[1]["owner_scope"] == CONTROLLER
    assert result[1]["guard"] is None
    assert result[10]["guard"] == {"pre_accuracy": 0.5, "post_accuracy": 0.5}
    assert result[37]["phase"] == "b"
    assert result[37]["epoch"] == 1
    assert result[73]["guard"] is None
    assert result[76]["owner"] == "full"
    assert result[76]["guard"] == {
        "pre_accuracy": 0.25,
        "post_accuracy": 0.75,
        "delta": -0.5,
        "tolerance": 0.0,
        "examples_scored": 48,
    }
    assert result[100]["owner"] == "usage_growth"
    assert result[100]["outcome"] == "rolled_back"
    assert result[100]["guard"]["delta"] == 0.25
    assert all(row.keys() == result[0].keys() for row in result)
    assert SECRET not in repr(result)


@pytest.mark.parametrize(
    "fault",
    [
        "sleep_origin",
        "sleep_cell",
        "unavailable_sleep",
        "controller_scope",
        "controller_attempt_alias",
        "controller_guard_missing",
        "trigger_disagreement",
        "owner_swap",
        "rollback_work",
        "outcome_drift",
        "guard_missing",
        "guard_nonfinite",
        "lost_tail",
    ],
)
def test_reject_invalid_saved_decision(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    data = _fixture(monkeypatch)
    records = data["decisions"]
    match fault:
        case "sleep_origin":
            records[0]["source_pointer"] = f"{ROOT}/cells/2/method_facts/sleep"
        case "sleep_cell":
            data["cells"][3]["original_method_facts"]["sleep"]["guard_post_accuracy"] = 0.5
        case "unavailable_sleep":
            records[0]["raw_record"]["guard_pre_accuracy"] = None
            data["cells"][3]["original_method_facts"]["sleep"]["guard_pre_accuracy"] = None
        case "controller_scope":
            records[1]["owner_scope"] = INDIVIDUAL
        case "controller_attempt_alias":
            records[10]["raw_record"]["attempted"] = 1
        case "controller_guard_missing":
            del records[1]["raw_record"]["guard_pre_accuracy"]
        case "trigger_disagreement":
            records[10]["trigger_reason"] = "adaptive"
        case "owner_swap":
            records[1], records[2] = records[2], records[1]
        case "rollback_work":
            records[100]["raw_record"]["event"]["replay"]["applied_updates"] = 1
        case "outcome_drift":
            records[100]["raw_record"]["event"]["outcome"] = "accepted"
        case "guard_missing":
            del records[73]["raw_record"]["event"]["guard"]
        case "guard_nonfinite":
            records[76]["raw_record"]["event"]["guard"]["delta"] = float("nan")
        case "lost_tail":
            records.pop()
        case _:
            pytest.fail(f"unknown defect {fault}")
    with pytest.raises(ValueError):
        decisions.project_decisions(data)
