"""Reconcile the recorded parent-control work with its train-only decisions.

The caller checks byte pins, manifest and role seals and retains the full
payload. This projection never runs the selector, guard or model.
"""

from typing import Any


Row = dict[str, Any]
_SEEDS = (347, 349, 353)
_GROWTH = ("usage_growth", "scheduled_growth", "random_growth")
_ARMS = (
    "backprop_off",
    "pc_off",
    "neutral_off",
    *_GROWTH,
    "backprop_13_off",
    "pc_13_off",
)
_WORK_FIELDS = {
    "executed_optimizer_updates": "wake",
    "wake_optimizer_updates": "wake",
    "guarded_attempts": "attempts",
    "guard_evaluations": "guard_evaluations",
    "guard_examples": "guard_examples",
    "accepted_own_sleep_events": "accepted",
    "rolled_back_events": "rollbacks",
    "applied_replay_updates": "applied",
    "rejected_executed_replay_updates": "rejected",
    "proposed_splits": "proposed_splits",
    "applied_splits": "applied_splits",
    "zero_add_guarded_attempts": "zero_add_guarded_attempts",
}


def _require(ok: bool, detail: str) -> None:
    if not ok:
        raise ValueError("parent work differs: " + detail)


def _counts(record: Row, **expected: int) -> None:
    for field, value in expected.items():
        _require(type(record[field]) is int and record[field] == value, field)


def _ordered(records: list[Row], names: tuple[str, ...]) -> None:
    _require(type(records) is list and [item["name"] for item in records] == list(names), "order")


def _observe(row: Row, decision: Row, epoch: int) -> None:
    """Include transient proposals even when the corresponding event rolled back."""
    due = epoch % 4 == 0
    add = int(epoch in (4, 8, 12, 16, 20))
    event = decision["event"]
    # Parent controls retained a shared buffer but spent no replay budget.
    _counts(
        event["replay"],
        proposed_updates=0,
        applied_updates=0,
        proposed_examples=0,
        applied_examples=0,
    )
    changes = event["changes"]
    proposed, applied = changes["proposed_split_pairs"], changes["applied_split_pairs"]
    _counts(decision, requested_add_count=add)
    _require(type(proposed) is list and len(proposed) == add, "split proposal count")
    if proposed:
        pair = proposed[0]
        _require(
            type(pair) is list
            and len(pair) == 2
            and all(type(n) is int and n >= 0 for n in pair)
            and pair[0] != pair[1],
            "split pair",
        )
    guard, outcome = event["guard"], event["outcome"]
    if due:
        _require(outcome in ("accepted", "rolled_back"), "guard outcome")
        _require(guard["role"] == "inner_guard", "guard role")
        _counts(guard, examples_scored=48 if epoch <= 12 else 24)
        row["guard_examples"] += guard["examples_scored"]
        row["attempts"] += 1
        row["accepted"] += int(outcome == "accepted")
        row["rollbacks"] += int(outcome == "rolled_back")
        # Epoch 24 still incurs guard work with an empty split budget.
        row["zero_add_guarded_attempts"] += int(not proposed)
    else:
        _require(guard is None and outcome == "skipped", "unguarded skip")
    committed = proposed if outcome == "accepted" else []
    _require(type(applied) is list and applied == committed, "committed splits")
    if applied:
        _require(all(type(n) is int for n in applied[0]), "committed split identifiers")
    before = row["width_final"]
    _counts(
        event,
        completed_epoch=epoch,
        before_width=before,
        proposed_width=before + len(proposed),
        final_width=before + len(applied),
    )
    row["proposed_splits"] += len(proposed)
    row["applied_splits"] += len(applied)
    row["width_peak"] = max(row["width_peak"], event["proposed_width"])
    row["width_final"] = event["final_width"]


def _seed_rows(seed: Row, expected_seed: int) -> list[Row]:
    _counts(seed, seed=expected_seed, executed_optimizer_updates=192)
    _require(seed["final_released"] is False, "released final role")
    methods = seed["methods"]
    _ordered(methods, _ARMS)
    by_arm: dict[str, Row] = {}
    for method in methods:
        name = method["name"]
        width = 13 if name in _ARMS[-2:] else 8
        _counts(
            method,
            width_initial=width,
            applied_replay_updates=0,
            rejected_executed_replay_updates=0,
        )
        by_arm[name] = {
            "seed": expected_seed,
            "arm": name,
            "wake": 0,
            "applied": method["applied_replay_updates"],
            "rejected": method["rejected_executed_replay_updates"],
            "attempts": 0,
            "accepted": 0,
            "rollbacks": 0,
            "guard_examples": 0,
            "proposed_splits": 0,
            "applied_splits": 0,
            "zero_add_guarded_attempts": 0,
            "width_initial": width,
            "width_final": width,
            "width_peak": width,
        }

    opportunities = seed["opportunities"]
    _require(type(opportunities) is list and len(opportunities) == 24, "opportunity count")
    for epoch, item in enumerate(opportunities, 1):
        _counts(item, epoch=(epoch - 1) % 12 + 1, global_epoch=epoch)
        _require(item["phase"] == ("a" if epoch <= 12 else "b"), "phase")
        _ordered(item["wake"], _ARMS)
        _ordered(item["decisions"], _GROWTH)
        for wake in item["wake"]:
            row = by_arm[wake["name"]]
            width = row["width_final"]
            _counts(wake, width=width, parameters=4 * width + 1)
            row["wake"] += 1
        for decision in item["decisions"]:
            _observe(by_arm[decision["name"]], decision, epoch)
        after = item["after_epoch_widths"]
        _require(set(after) == set(by_arm), "end-of-epoch arms")
        _counts(after, **{name: cell["width_final"] for name, cell in by_arm.items()})

    for method in methods:
        row = by_arm[method["name"]]
        _counts(
            method,
            wake_updates=row["wake"],
            own_sleep_attempts=row["attempts"],
            committed_sleep_events=row["accepted"],
            guard_evaluations=2 * row["attempts"],
            guard_examples=row["guard_examples"],
            width_final=row["width_final"],
            width_peak=row["width_peak"],
            parameters_final=4 * row["width_final"] + 1,
            parameters_peak=4 * row["width_peak"] + 1,
        )
        for key in ("guard_evaluations", "parameters_final", "parameters_peak"):
            row[key] = method[key]
    return list(by_arm.values())


def work_rows(result: Row, work: Row | None = None) -> list[Row]:
    """Return all 24 parent cells and compare the supplied attempt's audit work."""
    try:
        seeds = result["seed_results"]
        _require(type(seeds) is list and len(seeds) == len(_SEEDS), "seed coverage")
        rows: list[Row] = []
        for seed, number in zip(seeds, _SEEDS, strict=True):
            rows.extend(_seed_rows(seed, number))
        if work is not None:
            _require(type(work) is dict and work.keys() == _WORK_FIELDS.keys(), "audit fields")
            for field, key in _WORK_FIELDS.items():
                _counts(work, **{field: sum(row[key] for row in rows)})
        return rows
    except (AttributeError, KeyError, TypeError, IndexError) as exc:
        raise ValueError("incomplete parent work record") from exc
