"""Reconcile the recorded guard variants and expose only their original public facts."""

from __future__ import annotations

import math
from typing import Any

from src.app.historical_factor_work import _canonical
from src.app.historical_matrix_rows import FAMILIES

_Row = dict[str, Any]
_INDIVIDUAL = "individual_guarded_transaction"
_CONTROLLER = "neutral_controller_with_three_matched_appliers_not_three_independent_transactions"
_BOUNDARY = "individual_a_boundary_guarded_transaction"
_SLEEP_REASON = "original_outcome_no_separate_reason_field"
_SLEEP_TRIGGER = "fixed_original_a_boundary"
_ROOT = "/cost_references/projection"
_POLICIES = ("periodic", "adaptive", "no_sleep")
_REASONS = {"accepted": "guard_accepted", "rolled_back": "guard_rejected"}
_COMBINED = {
    "full",
    "minus_replay",
    "minus_gating",
    "minus_structure",
    "minus_schedule",
    "minus_difficulty",
    "minus_homeostasis",
    "minus_reset",
    "periodic_structure_only",
}
_APPLIED = ("applied_split_pairs", "applied_removed_prune_ids", "applied_scheduled_prune_ids")
_GUARD_KEYS = ("pre_accuracy", "post_accuracy", "delta", "tolerance", "examples_scored")


def _require(ok: bool, label: str) -> None:
    if not ok:
        raise ValueError(f"historical guard {label} differs")


def _integer(value: int) -> int:
    _require(type(value) is int and value >= 0, "counter")
    return value


def _fraction(value: Any) -> None:
    _require(
        type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1,
        "accuracy fraction",
    )


def _scores(record: _Row, outcome: str) -> _Row:
    pre, post = record["guard_pre_accuracy"], record["guard_post_accuracy"]
    _fraction(pre)
    _fraction(post)
    _require((post >= pre) == (outcome == "accepted"), "saved accuracy decision")
    return {"pre_accuracy": pre, "post_accuracy": post}


def _empty(row: _Row, keys: tuple[str, ...]) -> None:
    _require(all(row[key] == [] for key in keys), "uncommitted changes")


def _policy(raw: _Row, owner: str, outcome: str) -> _Row | None:
    attempted = outcome != "skipped"
    _require(
        raw["policy"] == owner and raw["attempted"] is attempted, "controller identity or attempt"
    )
    methods = raw["applied_ids_by_method"]
    _require(
        methods.keys() == {"backprop", "pc", "neutral"}
        and all(type(ids) is list for ids in methods.values()),
        "controller appliers",
    )
    if outcome != "accepted":
        _require(not any(methods.values()), "uncommitted controller replay")
    if not attempted:
        _require(
            raw["guard_pre_accuracy"] is None and raw["guard_post_accuracy"] is None,
            "skipped controller guard",
        )
        return None
    _require(owner != "no_sleep" and raw["trigger_reason"] == owner, "controller trigger")
    return _scores(raw, outcome)


def _transaction(event: _Row, outcome: str, epoch: int) -> _Row | None:
    _require(_integer(event["completed_epoch"]) == epoch, "completed epoch")
    replay = event["replay"]
    proposed = _integer(replay["proposed_updates"])
    applied = _integer(replay["applied_updates"])
    _require(applied <= proposed, "committed replay")
    if outcome != "accepted":
        _require(
            applied == 0 and _integer(event["final_width"]) == _integer(event["before_width"]),
            "uncommitted width or updates",
        )
        _empty(event["changes"], _APPLIED)
    guard = event["guard"]
    if outcome == "skipped":
        _require(guard is None and proposed == 0, "skipped guard or replay")
        return None
    _require(
        event["trigger_reason"] == "periodic" and type(guard) is dict,
        "transaction trigger or guard",
    )
    pre, post = guard["pre_accuracy"], guard["post_accuracy"]
    _fraction(pre)
    _fraction(post)
    delta, tolerance = guard["delta"], guard["tolerance"]
    # Check the stored sign against the recorded ordering. Never fill a
    # missing delta or replace it with a subtraction of displayed fractions.
    _require(
        type(delta) in (int, float)
        and math.isfinite(delta)
        and -1 <= delta <= 1
        and type(tolerance) in (int, float)
        and tolerance == 0
        and (delta > 0) == (pre > post)
        and (delta < 0) == (pre < post)
        and (outcome == "accepted") == (delta <= tolerance)
        and _integer(guard["examples_scored"]) == (48 if epoch <= 12 else 24),
        "recorded signed guard",
    )
    return {key: guard[key] for key in _GUARD_KEYS}


def _record(
    row: _Row, owner: str, family: str, seed: int, scope: str, phase: str, epoch: int, path: str
) -> _Row:
    _require(
        row["family"] == family
        and _integer(row["seed"]) == seed
        and row["owner"] == owner
        and row["owner_scope"] == scope
        and row["phase"] == phase
        and _integer(row["epoch"]) == epoch
        and row["source_pointer"] == path,
        "original ownership or pointer",
    )
    outcome = row["outcome"]
    _require(outcome in ("skipped", "accepted", "rolled_back"), "outcome")
    raw = row["raw_record"]
    guard: _Row | None
    if family == "sleep":
        _require(
            outcome != "skipped"
            and raw["outcome"] == outcome
            and row["reason"] == _SLEEP_REASON
            and row["trigger_reason"] == _SLEEP_TRIGGER,
            "fixed A boundary",
        )
        if outcome == "rolled_back":
            _empty(raw, _APPLIED[:2])
        guard = _scores(raw, outcome)
    else:
        scheduled = family == "schedule"
        event = raw if scheduled else raw["event"]
        _require(
            all(row[key] == event[key] for key in ("outcome", "reason", "trigger_reason")),
            "raw decision linkage",
        )
        if outcome == "skipped":
            _require(
                (row["trigger_reason"], row["reason"])
                in (("not_due", "schedule_not_due"), ("disabled", "sleep_disabled")),
                "skipped declaration",
            )
        else:
            _require(row["reason"] == _REASONS[outcome], "guard reason")
        if scheduled:
            guard = _policy(raw, owner, outcome)
        else:
            _require(raw["name"] == owner, "individual owner")
            guard = _transaction(event, outcome, epoch if phase == "a" else epoch + 12)
    # Only scalar public facts cross. A matched applier is not a new decision.
    return {
        "family": family,
        "seed": seed,
        "owner": owner,
        "owner_scope": scope,
        "phase": phase,
        "epoch": epoch,
        "outcome": outcome,
        "reason": row["reason"],
        "trigger_reason": row["trigger_reason"],
        "guard": guard,
    }


def _owners(family: str, arms: tuple[str, ...]) -> tuple[str, ...]:
    if family == "schedule":
        return _POLICIES
    if family == "combined":
        return tuple(name for name in arms if name in _COMBINED)
    if family == "parent":
        return tuple(name for name in arms if name.endswith("_growth"))
    return ()


def _project(data: _Row) -> list[_Row]:
    rows = data["decisions"]
    cells = data["cells"]
    _require(type(rows) is list and type(cells) is list, "declarations")
    recorded = iter(rows)
    result = []
    context = cell = 0
    for family, (seeds, arms) in FAMILIES.items():
        for seed in seeds:
            if family == "sleep":
                for index, arm in enumerate(arms, start=cell):
                    item = cells[index]
                    _require(
                        item["family"] == family
                        and _integer(item["seed"]) == seed
                        and item["arm"] == arm,
                        "A boundary cell",
                    )
                    sleep = item["original_method_facts"]["sleep"]
                    if sleep is not None:
                        decision = next(recorded)
                        _require(
                            _canonical(decision["raw_record"]) == _canonical(sleep),
                            "A boundary origin",
                        )
                        path = f"{_ROOT}/cells/{index}/method_facts/sleep"
                        result.append(
                            _record(decision, arm, family, seed, _BOUNDARY, "a", 12, path)
                        )
            else:
                owners = _owners(family, arms)
                scope = _CONTROLLER if family == "schedule" else _INDIVIDUAL
                for turn in range(24):
                    base = f"{_ROOT}/seed_contexts/{context}/legacy_train_context/opportunities/{turn}/decisions"
                    phase, epoch = ("a" if turn < 12 else "b"), turn % 12 + 1
                    for position, owner in enumerate(owners):
                        result.append(
                            _record(
                                next(recorded),
                                owner,
                                family,
                                seed,
                                scope,
                                phase,
                                epoch,
                                f"{base}/{position}",
                            )
                        )
            context += 1
            cell += len(arms)
    _require(len(result) == len(rows), "surplus decision")
    return result


def project_decisions(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Reconcile the saved global order; the caller owns whole-body admission."""
    try:
        return _project(data)
    except (
        KeyError,
        AttributeError,
        IndexError,
        OverflowError,
        RecursionError,
        TypeError,
        StopIteration,
    ):
        raise ValueError("malformed historical decision record") from None
