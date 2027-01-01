"""Reconcile the pinned P6.3 combined train-only work ledger for historical display."""

from collections import Counter
from typing import Any

_Row = dict[str, Any]
_SEEDS = (263, 269, 271)
_CONTROLS = ("backprop_full_replay", "pc_full_replay", "neutral_full_replay")
_DECISIONS = (
    "full",
    "minus_replay",
    "minus_gating",
    "minus_structure",
    "minus_schedule",
    "minus_difficulty",
    "minus_homeostasis",
    "minus_reset",
    "periodic_structure_only",
)
_ARMS = (
    "backprop_off",
    "pc_off",
    "neutral_off",
    *_CONTROLS,
    *_DECISIONS,
    "backprop_14_off",
    "pc_14_off",
)
_COSTS = {
    "wake_optimizer_updates": "wake",
    "guarded_attempts": "attempts",
    "guard_evaluations": "guard_evaluations",
    "guard_examples": "guard_examples",
    "accepted_own_sleep_events": "accepted",
    "rolled_back_events": "rollbacks",
    "applied_replay_updates": "applied",
    "rejected_executed_replay_updates": "rejected",
}


def _require(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError(f"combined preflight {field} differs")


def _counts(row: _Row, **expected: int) -> None:
    for key, value in expected.items():
        _require(type(row[key]) is int and row[key] == value, key)


def _ordered(rows: list[_Row], names: tuple[str, ...]) -> None:
    _require(type(rows) is list and tuple(row["name"] for row in rows) == names, "arm order")


def _decision(event: _Row, arm: str, epoch: int, row: _Row, changes: Counter[str]) -> None:
    due = arm != "minus_schedule" and epoch % 4 == 0
    outcome = event["outcome"]
    accepted = outcome == "accepted"
    if due:
        _require(outcome in ("accepted", "rolled_back"), "guard outcome")
        examples = 48 if epoch <= 12 else 24
        _counts(event["guard"], examples_scored=examples)
        row["guard_examples"] += examples
        row["attempts"] += 1
        row["accepted" if accepted else "rollbacks"] += 1
        row["commits"] += int(accepted)
    else:
        _require(outcome == "skipped" and event["guard"] is None, "skipped guard")

    updates = 2 if due and arm not in ("minus_replay", "periodic_structure_only") else 0
    _counts(event["replay"], proposed_updates=updates, applied_updates=updates if accepted else 0)
    row["applied" if accepted else "rejected"] += updates
    facts = event["changes"]
    for suffix, key in (("split_pairs", "splits"), ("removed_prune_ids", "removed_prunes")):
        proposed, applied = facts[f"proposed_{suffix}"], facts[f"applied_{suffix}"]
        _require(
            type(proposed) is list
            and type(applied) is list
            and len(proposed) <= int(due and arm != "minus_structure")
            and applied == (proposed if accepted else []),
            "structural work",
        )
        changes[f"proposed_{key}"] += len(proposed)
        changes[f"applied_{key}"] += len(applied)
    # Include transient proposals even when rollback restores the previous width.
    before = row["width_final"]
    peak = before + len(facts["proposed_split_pairs"])
    final = before + len(facts["applied_split_pairs"]) - len(facts["applied_removed_prune_ids"])
    _counts(event, before_width=before, final_width=final)
    minimum, maximum = (7, 9) if arm == "periodic_structure_only" else (4, 14)
    _require(minimum <= final <= peak <= maximum, "width budget")
    row["width_final"] = final
    row["width_peak"] = max(row["width_peak"], peak)


def _opportunity(item: _Row, epoch: int, rows: dict[str, _Row], changes: Counter[str]) -> None:
    _counts(item, global_epoch=epoch, epoch=(epoch - 1) % 12 + 1)
    _require(item["phase"] == ("a" if epoch <= 12 else "b"), "phase")
    _ordered(item["decisions"], _DECISIONS)
    for decision in item["decisions"]:
        arm = decision["name"]
        _decision(decision["event"], arm, epoch, rows[arm], changes)

    selected = item["selected_ids"]
    _require(
        type(selected) is list
        and len(selected) == 2
        and len(set(selected)) == 2
        and all(type(value) is str and value for value in selected),
        "offered replay",
    )
    committed = item["decisions"][0]["event"]["outcome"] == "accepted"
    _require(
        item["applied_control_replay_ids"]
        == {arm: selected if committed else [] for arm in _CONTROLS},
        "full-controlled replay",
    )
    if committed:
        for arm in _CONTROLS:
            rows[arm]["applied"] += 2
        # Only the neutral consumer commits a sleep. It never attempts its own guard.
        rows["neutral_full_replay"]["commits"] += 1
    _counts(item["after_epoch_widths"], **{arm: row["width_final"] for arm, row in rows.items()})


def _seed_rows(seed: _Row, number: int, changes: Counter[str]) -> list[_Row]:
    _counts(seed, seed=number)
    _require(seed["final_released"] is False, "final seal")
    _ordered(seed["methods"], _ARMS)
    opportunities = seed["opportunities"]
    _require(type(opportunities) is list and len(opportunities) == 24, "opportunities")
    rows: dict[str, _Row] = {}
    for arm in _ARMS:
        initial = 14 if arm in _ARMS[-2:] else 8
        rows[arm] = dict(
            seed=number,
            arm=arm,
            wake=24,
            applied=0,
            rejected=0,
            attempts=0,
            accepted=0,
            rollbacks=0,
            commits=0,
            guard_examples=0,
            width_initial=initial,
            width_peak=initial,
            width_final=initial,
        )
    for index, item in enumerate(opportunities, start=1):
        _opportunity(item, index, rows, changes)
    for method in seed["methods"]:
        row = rows[method["name"]]
        row["guard_evaluations"] = 2 * row["attempts"]
        row["parameters_final"] = 4 * row["width_final"] + 1
        row["parameters_peak"] = 4 * row["width_peak"] + 1
        _counts(
            method,
            wake_updates=row["wake"],
            applied_replay_updates=row["applied"],
            rejected_executed_replay_updates=row["rejected"],
            own_sleep_attempts=row["attempts"],
            committed_sleep_events=row["commits"],
            guard_evaluations=row["guard_evaluations"],
            guard_examples=row["guard_examples"],
            width_initial=row["width_initial"],
            width_final=row["width_final"],
            width_peak=row["width_peak"],
            parameters_initial=4 * row["width_initial"] + 1,
            parameters_final=row["parameters_final"],
            parameters_peak=row["parameters_peak"],
        )
    total = sum(row["wake"] + row["applied"] + row["rejected"] for row in rows.values())
    _counts(seed, executed_optimizer_updates=total)
    return list(rows.values())


def work_rows(result: _Row, work: _Row | None = None) -> list[_Row]:
    """Check the saved decision costs against all 51 cells and the supplied worker audit."""
    try:
        _require(
            result["outer_selection_scored"] is False and result["final_released"] is False, "roles"
        )
        _ordered(result["manifest"]["arms"], _ARMS)
        seeds = result["seed_results"]
        _require(type(seeds) is list and result["manifest"]["seeds"] == list(_SEEDS), "seeds")
        changes: Counter[str] = Counter()
        rows = [
            row
            for seed, number in zip(seeds, _SEEDS, strict=True)
            for row in _seed_rows(seed, number, changes)
        ]
        if work is not None:
            totals = {key: sum(row[field] for row in rows) for key, field in _COSTS.items()}
            totals["executed_optimizer_updates"] = sum(
                seed["executed_optimizer_updates"] for seed in seeds
            )
            totals.update(changes)
            _require(type(work) is dict and work.keys() == totals.keys(), "audit fields")
            _counts(work, **totals)
        return rows
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("malformed combined train-only work") from exc
