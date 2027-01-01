"""Invented work ledgers only, without workers, datasets or study readers."""

from collections.abc import Callable
from copy import deepcopy
from typing import Any

import pytest

import src.app.historical_combined_work as combined
import src.app.historical_parent_work as parent
import src.app.historical_schedule_work as schedule

Row = dict[str, Any]
Fixture = Callable[[], tuple[Row, Row]]
Project = Callable[[Row, Row], list[Row]]
SEEDS = {"schedule": (79, 83, 89), "combined": (263, 269, 271), "parent": (347, 349, 353)}
HEADS = ("backprop", "pc", "neutral")
POLICIES = ("periodic", "adaptive", "no_sleep")
SCHEDULE = [f"{head}_{policy}" for policy in POLICIES for head in HEADS] + [
    "backprop_12_no_sleep",
    "pc_12_no_sleep",
]
OFF = ["backprop_off", "pc_off", "neutral_off"]
MATCHED = ["backprop_full_replay", "pc_full_replay", "neutral_full_replay"]
DECISIONS = [
    "full",
    "minus_replay",
    "minus_gating",
    "minus_structure",
    "minus_schedule",
    "minus_difficulty",
    "minus_homeostasis",
    "minus_reset",
    "periodic_structure_only",
]
COMBINED = OFF + MATCHED + DECISIONS + ["backprop_14_off", "pc_14_off"]
GROWTH = ["usage_growth", "scheduled_growth", "random_growth"]
PARENT = OFF + GROWTH + ["backprop_13_off", "pc_13_off"]


def _method(
    name: str,
    width: int = 8,
    *,
    peak: int | None = None,
    applied: int = 0,
    rejected: int = 0,
    attempts: int = 0,
    commits: int = 0,
    schedule_arm: bool = False,
) -> Row:
    peak = width if peak is None else peak
    row: Row = dict(
        name=name,
        width_initial=width,
        width_final=width,
        width_peak=peak,
        parameters_initial=4 * width + 1,
        parameters_final=4 * width + 1,
        parameters_peak=4 * peak + 1,
        wake_updates=24,
        applied_replay_updates=applied,
        rejected_executed_replay_updates=rejected,
        guard_evaluations=2 * attempts,
    )
    if schedule_arm:
        row.update(sleep_attempts=attempts, controller_accepted_events=commits)
    else:
        row.update(
            own_sleep_attempts=attempts,
            committed_sleep_events=commits,
            guard_examples=216 if attempts else 0,
        )
    return row


def _slot(epoch: int) -> Row:
    return dict(phase="a" if epoch <= 12 else "b", epoch=(epoch - 1) % 12 + 1, global_epoch=epoch)


def _result(kind: str, methods: list[Row], opportunities: list[Row], updates: int) -> Row:
    # Copies isolate each seed, even when all three use the same invented work pattern.
    seeds = [
        dict(
            seed=seed,
            final_released=False,
            methods=deepcopy(methods),
            opportunities=deepcopy(opportunities),
            executed_optimizer_updates=updates,
        )
        for seed in SEEDS[kind]
    ]
    return dict(
        protocol_id=f"continual_{kind}_factor_train_only_v1",
        manifest=dict(seeds=list(SEEDS[kind]), arms=[{"name": row["name"]} for row in methods]),
        seed_results=seeds,
        outer_selection_scored=False,
        final_released=False,
    )


def _schedule() -> tuple[Row, Row]:
    methods = []
    for name in SCHEDULE:
        head, policy = name.split("_", 1)
        commits = {"periodic": 5, "adaptive": 1}.get(policy, 0)
        owner = head == "neutral"
        rollback = owner and policy == "periodic"
        methods.append(
            _method(
                name,
                12 if "12_" in name else 8,
                applied=2 * commits,
                rejected=2 if rollback else 0,
                attempts=commits + int(rollback) if owner else 0,
                commits=commits,
                schedule_arm=True,
            )
        )
    slots = []
    for epoch in range(1, 25):
        ids = [f"given-{epoch}-first", f"given-{epoch}-last"]
        decisions = []
        for policy in POLICIES:
            outcome = "skipped"
            if policy == "periodic" and epoch % 4 == 0:
                outcome = "rolled_back" if epoch == 4 else "accepted"
            if policy == "adaptive" and epoch == 8:
                outcome = "accepted"
            proposed = ids if outcome != "skipped" else []
            applied = ids if outcome == "accepted" else []
            decisions.append(
                dict(
                    policy=policy,
                    attempted=outcome != "skipped",
                    outcome=outcome,
                    proposed_replay_updates=len(proposed),
                    proposed_replay_ids=list(proposed),
                    applied_ids_by_method={head: list(applied) for head in HEADS},
                )
            )
        slots.append(dict(**_slot(epoch), selected_ids=ids, decisions=decisions))
    # Three matched heads pay each applied update, only the owner pays for rejected work.
    work = dict(
        executed_optimizer_updates=906,
        guarded_attempts=21,
        accepted_sleep_events=18,
        rolled_back_events=3,
        applied_replay_updates=108,
        rejected_executed_replay_updates=6,
    )
    return _result("schedule", methods, slots, 302), work


def _event(epoch: int, outcome: str, *, add: int = 0, replay: int = 0) -> Row:
    guard = None
    if outcome != "skipped":
        guard = dict(role="inner_guard", examples_scored=48 if epoch <= 12 else 24)
    return dict(
        completed_epoch=epoch,
        outcome=outcome,
        guard=guard,
        before_width=8,
        proposed_width=8 + add,
        final_width=8,
        replay=dict(
            proposed_updates=replay,
            applied_updates=replay if outcome == "accepted" else 0,
            proposed_examples=replay,
            applied_examples=replay if outcome == "accepted" else 0,
        ),
        changes=dict(
            proposed_split_pairs=[[0, 8]] if add else [],
            applied_split_pairs=[],
            proposed_removed_prune_ids=[],
            applied_removed_prune_ids=[],
        ),
    )


def _wake(widths: dict[str, int]) -> list[Row]:
    return [
        dict(name=name, width=width, parameters=4 * width + 1) for name, width in widths.items()
    ]


def _combined() -> tuple[Row, Row]:
    widths = {name: 14 if "_14_" in name else 8 for name in COMBINED}
    methods = []
    for name in COMBINED:
        if name == "full":
            methods.append(_method(name, peak=9, applied=10, rejected=2, attempts=6, commits=5))
            continue
        owner = name in DECISIONS and name != "minus_schedule"
        replays = owner and name not in ("minus_replay", "periodic_structure_only")
        methods.append(
            _method(
                name,
                widths[name],
                applied=10 if name in MATCHED else 12 if replays else 0,
                attempts=6 if owner else 0,
                commits=5 if name == "neutral_full_replay" else 6 if owner else 0,
            )
        )
    slots = []
    for epoch in range(1, 25):
        ids = [f"shared-{epoch}-left", f"shared-{epoch}-right"]
        due = epoch % 4 == 0
        choices = []
        for name in DECISIONS:
            attempted = due and name != "minus_schedule"
            replay = attempted and name not in ("minus_replay", "periodic_structure_only")
            rollback = name == "full" and epoch == 4
            outcome = "rolled_back" if rollback else "accepted" if attempted else "skipped"
            choices.append(
                dict(
                    name=name,
                    proposed_replay_ids=list(ids) if replay else [],
                    applied_replay_ids=list(ids) if replay and not rollback else [],
                    event=_event(epoch, outcome, add=int(rollback), replay=2 if replay else 0),
                )
            )
        matched = ids if due and epoch != 4 else []
        slots.append(
            dict(
                **_slot(epoch),
                selected_ids=ids,
                applied_control_replay_ids={name: list(matched) for name in MATCHED},
                decisions=choices,
                after_epoch_widths=dict(widths),
                wake=_wake(widths),
            )
        )
    # The first full rollback spends two updates. None of its three controls replay then.
    work = dict(
        executed_optimizer_updates=1530,
        wake_optimizer_updates=1224,
        guarded_attempts=144,
        guard_evaluations=288,
        guard_examples=5184,
        accepted_own_sleep_events=141,
        rolled_back_events=3,
        applied_replay_updates=300,
        rejected_executed_replay_updates=6,
        proposed_splits=3,
        applied_splits=0,
        proposed_removed_prunes=0,
        applied_removed_prunes=0,
    )
    return _result("combined", methods, slots, 510), work


def _parent() -> tuple[Row, Row]:
    widths = {name: 13 if "_13_" in name else 8 for name in PARENT}
    methods = [
        _method(name, widths[name], peak=9, attempts=6, commits=1)
        if name in GROWTH
        else _method(name, widths[name])
        for name in PARENT
    ]
    slots = []
    for epoch in range(1, 25):
        # All five attempted adds roll back. The final guarded zero-add commits.
        add = int(epoch in (4, 8, 12, 16, 20))
        outcome = "rolled_back" if add else "accepted" if epoch == 24 else "skipped"
        slots.append(
            dict(
                **_slot(epoch),
                wake=_wake(widths),
                after_epoch_widths=dict(widths),
                decisions=[
                    dict(name=name, requested_add_count=add, event=_event(epoch, outcome, add=add))
                    for name in GROWTH
                ],
            )
        )
    work = dict(
        executed_optimizer_updates=576,
        wake_optimizer_updates=576,
        guarded_attempts=54,
        guard_evaluations=108,
        guard_examples=1944,
        accepted_own_sleep_events=9,
        rolled_back_events=45,
        applied_replay_updates=0,
        rejected_executed_replay_updates=0,
        proposed_splits=45,
        applied_splits=0,
        zero_add_guarded_attempts=9,
    )
    return _result("parent", methods, slots, 192), work


def _check_order(rows: list[Row], kind: str, names: list[str]) -> None:
    assert [(row["seed"], row["arm"]) for row in rows] == [
        (seed, arm) for seed in SEEDS[kind] for arm in names
    ]
    assert all(row["wake"] == 24 for row in rows)
    assert all(row["parameters_final"] == 4 * row["width_final"] + 1 for row in rows)
    assert all(row["parameters_peak"] == 4 * row["width_peak"] + 1 for row in rows)


def test_schedule_separates_shared_commits_from_the_cost_of_a_refusal() -> None:
    result, audit = _schedule()
    rows = schedule.work_rows(result, audit)
    _check_order(rows, "schedule", SCHEDULE)
    assert [(r["commits"], r["applied"]) for r in rows[:3]] == [(5, 10)] * 3
    assert [(r["attempts"], r["rejected"]) for r in rows[:3]] == [(0, 0), (0, 0), (6, 2)]
    assert rows[2]["rollbacks"] == 1
    assert rows[2]["accepted"] == 5
    assert rows[5]["accepted"] == 1
    assert rows[5]["guard_evaluations"] == 2
    assert rows[8]["attempts"] == rows[10]["applied"] == 0
    assert rows[-1]["width_final"] == 12


def test_combined_preserves_rollback_cost_without_charging_the_matched_consumers() -> None:
    result, audit = _combined()
    rows = combined.work_rows(result, audit)
    _check_order(rows, "combined", COMBINED)
    assert [(r["applied"], r["rejected"]) for r in rows[3:6]] == [(10, 0)] * 3
    assert [r["commits"] for r in rows[3:6]] == [0, 0, 5]
    assert rows[5]["attempts"] == rows[5]["accepted"] == 0
    full = rows[6]
    assert (full["attempts"], full["accepted"], full["rollbacks"]) == (6, 5, 1)
    assert (full["width_peak"], full["width_final"]) == (9, 8)
    assert (full["applied"], full["rejected"], full["guard_examples"]) == (10, 2, 216)
    assert rows[7]["attempts"] == 6 and rows[7]["applied"] == 0
    assert rows[10]["attempts"] == 0
    assert rows[-1]["width_initial"] == 14


def test_parent_counts_transient_capacity_and_last_guard_without_replay() -> None:
    result, audit = _parent()
    rows = parent.work_rows(result, audit)
    _check_order(rows, "parent", PARENT)
    assert all(row["rejected"] == row["applied"] == 0 for row in rows)
    for row in rows[3:6]:
        assert (row["attempts"], row["accepted"], row["rollbacks"]) == (6, 1, 5)
        assert (row["guard_evaluations"], row["guard_examples"]) == (12, 216)
        assert (row["width_initial"], row["width_peak"], row["width_final"]) == (8, 9, 8)
        assert (row["proposed_splits"], row["applied_splits"]) == (5, 0)
        assert row["zero_add_guarded_attempts"] == 1
    assert rows[-1]["width_final"] == 13


@pytest.mark.parametrize(
    ("fixture", "project"),
    [
        (_schedule, schedule.work_rows),
        (_combined, combined.work_rows),
        (_parent, parent.work_rows),
    ],
)
@pytest.mark.parametrize(
    "fault",
    [
        "seed",
        "seal",
        "arm",
        "slot",
        "phase",
        "wake",
        "boolean",
        "peak",
        "executed",
        "receipt",
    ],
)
def test_reject_reordered_unsealed_or_miscounted_work(
    fixture: Fixture, project: Project, fault: str
) -> None:
    result, work = fixture()
    seed = result["seed_results"][-1]
    methods = seed["methods"]
    if fault == "seed":
        seed["seed"] = result["seed_results"][0]["seed"]
    elif fault == "seal":
        seed["final_released"] = True
    elif fault == "arm":
        methods[0], methods[1] = methods[1], methods[0]
    elif fault == "slot":
        seed["opportunities"].pop()
    elif fault == "phase":
        seed["opportunities"][12]["phase"] = "a"
    elif fault == "wake":
        methods[0]["wake_updates"] = 23
    elif fault == "boolean":
        methods[-1]["applied_replay_updates"] = False
    elif fault == "peak":
        methods[-1]["parameters_peak"] += 1
    elif fault == "executed":
        seed["executed_optimizer_updates"] -= 1
    elif fault == "receipt":
        work["guarded_attempts"] += 1
    with pytest.raises(ValueError):
        project(result, work)


@pytest.mark.parametrize(
    "fault",
    [
        "policy",
        "duplicate",
        "proposal",
        "attempt",
        "matched",
        "denied",
        "owner",
        "rejected",
        "commits",
    ],
)
def test_schedule_rejects_detached_or_misassigned_replay(fault: str) -> None:
    result, work = _schedule()
    seed = result["seed_results"][0]
    methods, slots = seed["methods"], seed["opportunities"]
    refused = slots[3]["decisions"][0]
    paid = slots[7]["decisions"][1]
    if fault == "policy":
        paid["policy"] = "periodic"
    elif fault == "duplicate":
        slots[0]["selected_ids"][1] = slots[0]["selected_ids"][0]
    elif fault == "proposal":
        refused["proposed_replay_updates"] = 0
    elif fault == "attempt":
        refused["attempted"] = 1
    elif fault == "matched":
        paid["applied_ids_by_method"]["pc"].reverse()
    elif fault == "denied":
        refused["applied_ids_by_method"]["neutral"] = slots[3]["selected_ids"]
    elif fault == "owner":
        methods[0]["sleep_attempts"] = 6
    elif fault == "rejected":
        methods[2]["rejected_executed_replay_updates"] = 0
    elif fault == "commits":
        methods[3]["controller_accepted_events"] = 0
    with pytest.raises(ValueError):
        schedule.work_rows(result, work)


@pytest.mark.parametrize(
    "fault",
    [
        "match",
        "denied",
        "neutral",
        "guard",
        "ungated",
        "phantom",
        "peak",
        "foreign",
        "audit",
    ],
)
def test_combined_rejects_drift_in_controls_owner_work_and_transient_width(fault: str) -> None:
    result, work = _combined()
    seed = result["seed_results"][1]
    slots = seed["opportunities"]
    refused = slots[3]["decisions"][0]["event"]
    if fault == "match":
        slots[7]["applied_control_replay_ids"]["pc_full_replay"].reverse()
    elif fault == "denied":
        slots[3]["applied_control_replay_ids"]["backprop_full_replay"] = slots[3]["selected_ids"]
    elif fault == "neutral":
        seed["methods"][5]["committed_sleep_events"] = 0
    elif fault == "guard":
        refused["guard"]["examples_scored"] = 24
    elif fault == "ungated":
        slots[0]["decisions"][0]["event"]["outcome"] = "accepted"
    elif fault == "phantom":
        refused["replay"]["applied_updates"] = 2
    elif fault == "peak":
        seed["methods"][6]["width_peak"] = 8
    elif fault == "foreign":
        slots[3]["decisions"][1]["event"]["replay"]["proposed_updates"] = 2
    elif fault == "audit":
        work["proposed_splits"] = 0
    with pytest.raises(ValueError):
        combined.work_rows(result, work)


@pytest.mark.parametrize(
    "fault",
    [
        "source",
        "requested",
        "guard",
        "applied",
        "capacity",
        "commit",
        "replay",
        "terminal",
        "audit",
    ],
)
def test_parent_rejects_invalid_adds_guards_and_rollback_capacity(fault: str) -> None:
    result, work = _parent()
    seed = result["seed_results"][0]
    slots = seed["opportunities"]
    first = slots[3]["decisions"][0]
    refused = first["event"]
    if fault == "source":
        refused["changes"]["proposed_split_pairs"] = [[0, 0]]
    elif fault == "requested":
        first["requested_add_count"] = True
    elif fault == "guard":
        refused["guard"]["role"] = "validation"
    elif fault == "applied":
        refused["changes"]["applied_split_pairs"] = [[0, 8]]
    elif fault == "capacity":
        slots[4]["wake"][3]["parameters"] = 37
    elif fault == "commit":
        slots[3]["after_epoch_widths"]["usage_growth"] = 9
    elif fault == "replay":
        refused["replay"]["proposed_examples"] = 1
    elif fault == "terminal":
        slots[-1]["decisions"][2]["event"]["guard"] = None
    elif fault == "audit":
        work["zero_add_guarded_attempts"] = 0
    with pytest.raises(ValueError):
        parent.work_rows(result, work)
