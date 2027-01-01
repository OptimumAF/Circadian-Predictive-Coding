"""Invented checkpoint labels, scalar storage facts and private sentinel fields only."""

from typing import Any

import pytest

import src.app.historical_retention_rows as saved

Row = dict[str, Any]
STAGES = ("initial", "after_a", "after_b")
# Replay can be off while the arm still stores the shared examples.
ARMS = ("backprop_off", "pc_off", "circadian_off")
FAMILIES = {
    "gating": ((101,), ("ordinary_pc", "neutral_circadian")),
    "replay": ((101,), ARMS),
    "combined": ((263,), ("full",)),
}
TOTAL = "owned_plus_shared_array_bytes_before_copies"
IDS = [str(i) * 64 for i in range(1, 9)]
BASE = "not_applicable"
EMPTY = "configured_empty"
HELD = "retained"
CPC = "src.core.circadian_predictive_coding.CircadianPredictiveCodingNetwork"
PC = "src.core.predictive_coding.PredictiveCodingNetwork"
MODELS = dict(ordinary_pc=PC, pc_off=PC, backprop_off="src.core.backprop_mlp.BackpropMLP")
REASONS = {
    BASE: "closed_baseline_state_has_no_owned_replay_buffer",
    "disabled": "original_circadian_zero_memory_state_no_retention_budget",
    EMPTY: "original_configured_empty_view",
    HELD: "original_owned_array_proof",
}


def _owner(path: str, status: str) -> tuple[Row, list[Row]]:
    if status == BASE:
        return {}, []
    memory: Row = {"deque": [], "maxlen": 0 if status == "disabled" else None}
    values: Row = {"_replay_memory": memory, "_replay_updates": 0}
    if status != "disabled":
        prefix = "src.core.circadian_predictive_coding."
        values.update(
            _replay_retention_budget=dict(
                dataclass=prefix + "ReplayRetentionBudget",
                fields=dict(max_examples=8, max_bytes=192),
            ),
            _replay_retention_policy=dict(
                dataclass="src.core.replay_retention.ReplayRetentionPolicy",
                fields=dict(name="recent_fifo", seed=None),
            ),
            _replay_observed_ids={"set": list(IDS) if status == HELD else []},
            _replay_duplicate_ids={"set": []},
            _replay_exposed_ids={"set": []},
            _replay_duplicate_occurrences=0,
            _replay_exposure_updates=0,
        )
    state = {
        key: dict(value=values[key], json_pointer=f"{path}/state/fields/state/dict/{i}/1")
        for i, key in enumerate(sorted(values))
    }
    proofs: list[Row] = []
    if status == HELD:
        for i, marker in enumerate(IDS):
            base = f"{state['_replay_memory']['json_pointer']}/deque/{i}/fields"
            features = dict(array_dtype="<f8", shape=[1, 2], bytes_sha256=marker)
            target = dict(array_dtype="<f8", shape=[1, 1], bytes_sha256="f" * 64)
            memory["deque"].append(
                dict(
                    dataclass="src.core.circadian_predictive_coding.ReplaySnapshot",
                    fields=dict(
                        input_batch=features,
                        target_batch=target,
                        priority=0.5,
                        positive_fraction=1.0,
                    ),
                )
            )
            proofs.append(
                dict(
                    deque_index=i,
                    input_array_bytes=16,
                    target_array_bytes=8,
                    input_array=dict(features),
                    target_array=dict(target),
                    input_json_pointer=base + "/input_batch",
                    target_json_pointer=base + "/target_batch",
                )
            )
    return state, proofs


def _checkpoint(index: int, arm: str, stage: str) -> Row:
    path = f"/seed_results/{index}/{stage}/{arm}"
    status, view = BASE, None
    if arm == "neutral_circadian":
        status = "disabled"
    if arm in ("circadian_off", "full"):
        status = EMPTY if stage == "initial" else HELD
        ids = [] if status == EMPTY else list(IDS)
        view = dict(retained_bytes=192 if ids else 0, example_count=len(ids), sample_ids=ids)
    state, proofs = _owner(path, status)
    return dict(
        checkpoint_json_pointer=path,
        retention_json_pointer=path + "/retention",
        checkpoint_identity=dict(byte_count=19, sha256="c" * 64),
        state_sha256="d" * 64,
        parameter_sha256="e" * 64,
        model_type=MODELS.get(arm, CPC),
        retention_status=status,
        retention_reason=REASONS[status],
        retention=view,
        owned_array_bytes=192 if status == HELD else 0,
        owned_array_bytes_unit="array_bytes",
        owned_array_bytes_status="derived",
        owned_array_bytes_scope=(
            "individual_owned_input_target_arrays_at_named_checkpoint_before_copies_"
            "excludes_shared_FIFO_and_process_RSS"
        ),
        owned_state_fields=state,
        owned_array_fingerprints=proofs,
        sample_identity_scope=(
            "original_sorted_content_ID_view_and_ordered_array_fingerprints_"
            "no_new_sample_values_or_content_ID_rehash"
        ),
    )


def _stage(index: int, stage: str) -> Row:
    active = index != 0 and stage != "initial"
    base = f"/seed_results/{index}"
    reason = "no_shared_FIFO_in_original_family"
    links: list[str] = []
    path = f"{base}/{stage}"
    if active:
        branch = "boundaries" if index == 1 else "opportunities"
        location = (2, 5) if index == 1 else (11, 23)
        path = f"{base}/legacy_train_facts/{branch}/{location[1 if stage == 'after_b' else 0]}"
        reason = "original_stage_last_shared_FIFO_record"
    elif index:
        reason = "original_shared_FIFO_constructor_empty_before_first_wake"
        links = [
            "src/core/shared_replay_schedule.py:SharedReplayBuffer.__init__",
            "src/app/continual_confirmation_training.py:_train_a",
        ]
    return dict(
        owned_array_bytes=192 if active else 0,
        shared_fifo_array_bytes=192 if active else 0,
        owned_plus_shared_array_bytes_before_copies=384 if active else 0,
        shared_fifo=dict(
            sample_order_ids=IDS[::-1] if active else [],
            example_count=8 if active else 0,
            array_bytes=192 if active else 0,
            measurement_status="measured" if active else "derived",
            reason=reason,
            json_pointer=path,
            protocol_source_references=links,
        ),
    )


def _inventory(index: int, measured: bool) -> Row:
    return dict(
        status="measured" if measured else "unmeasured",
        value=192 if measured else None,
        unit="array_bytes",
        scope="individual_arm_owned_retention_before_copies_excludes_shared_FIFO"
        if measured
        else "individual_arm_original_training",
        reason="original_owned_retention_field_not_process_RSS"
        if measured
        else (
            "per_arm_owned_retention_not_present_in_this_raw_method_projection_"
            "use_exact_group_work_and_original_checkpoint_proof"
        ),
        source_pointers=[f"/cost_references/projection/cells/{index}/method_facts"],
    )


@pytest.fixture
def ledger(monkeypatch: pytest.MonkeyPatch) -> Row:
    monkeypatch.setattr(saved, "FAMILIES", FAMILIES)
    rows: list[Row] = []
    contexts: list[Row] = []
    for index, (family, (seeds, arms)) in enumerate(FAMILIES.items()):
        base = f"/seed_results/{index}"
        contexts.append(
            dict(
                family=family,
                seed=seeds[0],
                training_context_json_pointer=base,
                roles_json_pointer=base + "/roles",
                roles=["private"],
                stages={stage: _stage(index, stage) for stage in STAGES},
            )
        )
        for arm in arms:
            rows.append(
                dict(
                    family=family,
                    seed=seeds[0],
                    arm=arm,
                    roles_json_pointer=base + "/roles",
                    checkpoints={stage: _checkpoint(index, arm, stage) for stage in STAGES},
                    original_inventory_field=_inventory(len(rows), arm == "full"),
                )
            )
    return dict(
        rows=rows,
        contexts=contexts,
        coverage=dict(
            cells=6,
            checkpoints=18,
            contexts=3,
            stage_contexts=9,
            projection_gaps_resolved=5,
            retention_status_counts={BASE: 9, "disabled": 3, EMPTY: 2, HELD: 4},
            owned_array_pairs=32,
        ),
        stage_totals={
            stage: dict(
                owned_array_bytes=0 if stage == "initial" else 384,
                shared_fifo_array_bytes=0 if stage == "initial" else 384,
                owned_plus_shared_array_bytes_before_copies=0 if stage == "initial" else 768,
            )
            for stage in STAGES
        },
    )


def test_public_projection(ledger: Row) -> None:
    rows, contexts = saved.project_rows(ledger)
    assert len(rows) == 6 and len(contexts) == 3
    cells = iter(rows)
    for i, (family, (seeds, arms)) in enumerate(FAMILIES.items()):
        group = {}
        for stage in STAGES:
            busy = i != 0 and stage != "initial"
            group[stage] = {
                "owned_array_bytes": 192 if busy else 0,
                "shared_fifo_array_bytes": 192 if busy else 0,
                TOTAL: 384 if busy else 0,
                "shared_fifo_example_count": 8 if busy else 0,
            }
        identity = dict(family=family, seed=seeds[0], context_index=i)
        assert contexts[i] == dict(**identity, stages=group)
        for arm in arms:
            points = {}
            for stage in STAGES:
                status = "disabled" if arm == "neutral_circadian" else BASE
                if arm in ("circadian_off", "full"):
                    status = EMPTY if stage == "initial" else HELD
                points[stage] = dict(
                    retention_status=status,
                    retention_view_null=status in (BASE, "disabled"),
                    owned_array_bytes=192 if status == HELD else 0,
                )
            observed = arm == "full"
            assert next(cells) == dict(
                **identity,
                arm=arm,
                checkpoints=points,
                original_inventory_gap=not observed,
                original_inventory_field=dict(
                    status="measured" if observed else "unmeasured", value=192 if observed else None
                ),
            )


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("base.owned_array_bytes", False),
        ("off.retention_status", BASE),
        ("off.owned_state_fields._replay_memory.value.maxlen", False),
        ("empty.retention", None),
        ("last.checkpoint_json_pointer", "/wrong"),
        ("last.owned_array_bytes", 384),
        ("last.owned_array_bytes_unit", "RSS_bytes"),
        ("last.retention.example_count", 8.0),
        ("last.retention.retained_bytes", 0),
        ("last.retention.sample_ids", IDS[:7] + ["9" * 64]),
        ("last.owned_array_fingerprints.7.input_array_bytes", 8),
        ("last.owned_array_fingerprints.7.deque_index", 6),
        ("group.family", "gating"),
        ("group.roles_json_pointer", "/seed_results/0/roles"),
        ("stage.shared_fifo.example_count", 7),
        ("stage.shared_fifo.sample_order_ids", [IDS[0]] * 8),
        ("stage.owned_array_bytes", 384),
        ("stage." + TOTAL, 576),
        ("prior.value", 0),
        ("gap.status", "measured"),
        ("counts.projection_gaps_resolved", 4),
        ("counts.owned_array_pairs", 31),
        ("totals.owned_array_bytes", 768),
    ],
)
def test_refuse_wrong_stage_owner_scope_or_join(ledger: Row, path: str, value: object) -> None:
    rows = ledger["rows"]
    points = rows[4]["checkpoints"]
    group = ledger["contexts"][1]
    aliases: Row = dict(
        base=rows[0]["checkpoints"]["after_a"],
        off=rows[1]["checkpoints"]["initial"],
        empty=points["initial"],
        last=points["after_b"],
        group=group,
        stage=group["stages"]["after_b"],
        prior=rows[-1]["original_inventory_field"],
        gap=rows[0]["original_inventory_field"],
        counts=ledger["coverage"],
        totals=ledger["stage_totals"]["after_a"],
    )
    root, *parts = path.split(".")
    record = aliases[root]
    for key in parts[:-1]:
        record = record[int(key) if key.isdecimal() else key]
    field = parts[-1]
    assert field in record
    record[field] = value
    with pytest.raises(ValueError):
        saved.project_rows(ledger)
