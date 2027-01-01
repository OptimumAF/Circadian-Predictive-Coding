"""In-memory cost rows with invented literals, independent of studies and producer imports."""

from typing import Any

import pytest

import src.app.historical_resource_rows as ledger

Row = dict[str, Any]
CONTEXT = "/cost_references/projection/seed_contexts/0"
CELL = "/cost_references/projection/cells"
OWNED = "owned_replay_array_bytes"
HISTORY = "parameter_history"


def _history(index: int) -> list[Row]:
    points: list[Row] = [
        dict(
            stage=stage,
            width=8,
            parameters=33,
            status="measured",
            source_pointer=f"{CELL}/{index}/checkpoints/{i}",
            reason="original_recorded_width_and_parameter_count",
        )
        for i, stage in enumerate(("initial", "after_a", "after_b"))
    ]
    if index == 0:
        points.append(
            dict(
                stage="transient_before_prune_or_rollback",
                width=9,
                parameters=37,
                status="derived",
                source_pointer=f"{CONTEXT}/legacy_train_context/opportunities/0/decisions/0/event",
                reason="parameters=4*recorded_width+1_for_original_two_input_one_output_head",
            )
        )
    return points


def _arm(index: int, arm: str) -> Row:
    root = f"{CELL}/{index}"
    owner = index == 0
    values: Row = dict(
        wake_updates=24,
        wake_presentations=1296,
        wake_latent_iterations=48,
        wake_example_iterations=2592,
        applied_replay_updates=2 if owner else 0,
        rejected_replay_updates=2 if owner else 0,
        executed_optimizer_updates=28 if owner else 24,
        applied_replay_presentations=2 if owner else 0,
        applied_replay_latent_iterations=4 if owner else 0,
        rejected_replay_latent_iterations=4 if owner else 0,
        optimizer_latent_iterations=56 if owner else 48,
        parameters_initial=33,
        parameters_after_a=33,
        parameters_after_b=33,
        parameters_peak=37 if owner else 33,
        parameter_history=_history(index),
        sleep_attempts=2 if owner else 0,
        guard_prediction_calls=4 if owner else 0,
        distinct_applied_replay_examples=2 if owner else 0,
        owned_replay_array_bytes=8 if owner else None,
        wall_time_seconds=None,
        peak_process_rss_bytes=None,
        sleep_guard_duration_seconds=None,
    )
    fields: dict[str, Row] = {}
    for key, value in values.items():
        scope = ledger.DEFAULT_SCOPE
        status = "unmeasured" if value is None else "derived"
        if key == OWNED and owner:
            status = "measured"
            scope = "individual_arm_owned_retention_before_copies_excludes_shared_FIFO"
        if key in ("parameters_initial", "parameters_after_a", "parameters_after_b"):
            status = "measured"
        if key == HISTORY:
            scope = "individual_arm_recorded_capacity_points"
        fields[key] = dict(
            value=value,
            status=status,
            unit=ledger.UNITS[key],
            scope=scope,
            reason=ledger.reason(key, status),
            source_pointers=ledger.pointers(key, root, CONTEXT),
        )
    return dict(family="combined", seed=101, arm=arm, context_index=0, fields=fields)


def _inventory() -> Row:
    # The two arms share one context. Its 12 FIFO bytes appear only once.
    rows = [_arm(0, "toy"), _arm(1, "other")]
    context = dict(
        family="combined",
        seed=101,
        json_pointer=CONTEXT,
        complete_context_identity={"sha256": "3" * 64, "byte_count": 19},
        cells=2,
        shared_fifo_bytes=12,
        shared_supply_observations=1,
        shared_selected_presentations=2,
        shared_distinct_selected_examples=2,
        retained_array_bytes_before_copies=20,
        owned_retained_array_bytes_before_copies=8,
        storage_scope=(
            "one_group_FIFO_plus_original_owned_model_arrays_before_checkpoint_copies_not_RSS"
        ),
        guarded_attempts=2,
        guard_prediction_calls=4,
        guard_examples=96,
        maximum_transient_width=9,
        supplemental_proof_count=0,
        history_scope=(
            "original_checkpoints_and_recorded_epoch_transaction_points_only_not_continuous_profiling"
        ),
    )
    totals = dict(
        cells=2,
        wake_updates=48,
        applied_replay_updates=2,
        rejected_executed_replay_updates=2,
        executed_optimizer_updates=52,
        guarded_attempts=2,
        guard_evaluations=4,
        guard_examples=96,
        retained_array_bytes_before_copies=20,
    )
    work = dict(
        by_seed=[dict(family="combined", seed=101, maximum_transient_width=9, **totals)],
        totals=totals,
        maximum_transient_width=9,
    )
    coverage = dict(
        cells=2,
        checkpoint_capacities=6,
        shared_contexts=1,
        resource_fields=46,
        run_resource_segments=4,
        status_counts=dict(measured=7, derived=32, unmeasured=7),
        parameter_history_points=7,
        shared_FIFO_bytes_across_distinct_contexts=12,
        owned_array_bytes_across_distinct_contexts_before_copies=8,
        per_arm_timing_or_RSS_measured=False,
    )
    return dict(rows=rows, contexts=[context], work=work, coverage=coverage)


@pytest.fixture
def inventory(monkeypatch: pytest.MonkeyPatch) -> Row:
    monkeypatch.setattr(ledger, "FAMILIES", {"combined": ((101,), ("toy", "other"))})
    return _inventory()


def test_keep_rollback_work_missing_values_and_transient_peak(inventory: Row) -> None:
    ledger.validate_rows(inventory)
    active, other = [row["fields"] for row in inventory["rows"]]
    assert active["executed_optimizer_updates"]["value"] == 28
    assert active["executed_optimizer_updates"]["unit"] == "optimizer_updates_including_rollback"
    assert active["peak_process_rss_bytes"]["unit"] == "RSS_bytes"
    assert active["parameter_history"]["value"][-1]["status"] == "derived"
    assert active["rejected_replay_updates"]["value"] == 2
    assert active["parameters_after_b"]["value"] == 33
    assert active["parameters_peak"]["value"] == 37
    assert active[OWNED]["value"] == 8
    assert other[OWNED]["value"] is None
    assert other["applied_replay_updates"]["value"] == 0
    assert inventory["contexts"][0]["shared_fifo_bytes"] == 12
    for fields in (active, other):
        assert fields["peak_process_rss_bytes"]["value"] is None
        assert fields["wall_time_seconds"]["status"] == "unmeasured"
        assert len(fields) == 23


@pytest.mark.parametrize(
    ("key", "field", "replacement"),
    [
        ("wall_time_seconds", "value", 0),
        ("peak_process_rss_bytes", "status", "measured"),
        ("sleep_guard_duration_seconds", "reason", ""),
        (OWNED, "scope", "shared_fifo"),
        ("parameters_initial", "status", "derived"),
        ("wake_updates", "unit", "seconds"),
        ("applied_replay_updates", "source_pointers", [f"{CELL}/1/method_facts/replay_updates"]),
        ("executed_optimizer_updates", "value", 26),
        ("optimizer_latent_iterations", "value", 52),
        ("rejected_replay_updates", "value", 2.0),
    ],
)
def test_reject_relabeling_or_omitting_rejected_work(
    inventory: Row, key: str, field: str, replacement: object
) -> None:
    inventory["rows"][0]["fields"][key][field] = replacement
    with pytest.raises(ValueError):
        ledger.validate_rows(inventory)


@pytest.mark.parametrize(
    ("index", "field", "replacement"),
    [
        (0, "stage", "after_a"),
        (1, "source_pointer", f"{CELL}/1/checkpoints/1"),
        (2, "parameters", 37),
        (3, "status", "measured"),
        (3, "width", 8),
    ],
)
def test_reject_unlinked_or_impossible_named_points(
    inventory: Row, index: int, field: str, replacement: object
) -> None:
    history = inventory["rows"][0]["fields"][HISTORY]["value"]
    history[index][field] = replacement
    with pytest.raises(ValueError):
        ledger.validate_rows(inventory)


@pytest.mark.parametrize(
    "fault",
    [
        "owner",
        "seed",
        "guard",
        "arm-join",
        "context-proof",
        "work-total",
        "peak",
        "double-fifo",
    ],
)
def test_reject_inconsistent_context_work_storage_or_coverage(inventory: Row, fault: str) -> None:
    context = inventory["contexts"][0]
    work = inventory["work"]
    if fault == "owner":
        context["owned_retained_array_bytes_before_copies"] = 20
    elif fault == "seed":
        work["by_seed"][0]["seed"] = 102
    elif fault == "guard":
        context["guard_prediction_calls"] = 2
    elif fault == "arm-join":
        inventory["rows"][1]["context_index"] = False
    elif fault == "context-proof":
        context["complete_context_identity"]["sha256"] = "x" * 64
    elif fault == "work-total":
        work["totals"]["executed_optimizer_updates"] = 50
    elif fault == "peak":
        work["maximum_transient_width"] = 8
    elif fault == "double-fifo":
        inventory["coverage"]["shared_FIFO_bytes_across_distinct_contexts"] = 24
    with pytest.raises(ValueError):
        ledger.validate_rows(inventory)
