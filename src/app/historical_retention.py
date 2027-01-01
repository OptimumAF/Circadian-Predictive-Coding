"""Admit the P6.10b1 pair and expose only historical retention accounting."""

from hashlib import sha256
from typing import Any

from src.app.historical_factor_work import _canonical, _decode
from src.app.historical_matrix_rows import FAMILIES
from src.app.historical_retention_rows import project_rows

_Row = dict[str, Any]
PINS = {
    f"p610-retention-costs{suffix}/retention-costs.result.json": (
        17_804_510,
        "3338c308a36425a82716e831bd276c46f6d2a2936d27afaec4930c239d04b970",
    )
    for suffix in ("", "-repeat")
}
SOURCE_COUNT = 121
SOURCE_MAP_SHA256 = "5ab335ea6959542f99cdd610b742ed8ee739d230ea540dca41abcab00645424c"
HANDOFF_ID = {
    "byte_count": 45_746,
    "sha256": "b70b9b2d9db8fe9a208485aae6a8868230b617f062fe88f6fcc367f3c8616932",
}
TRAINING_ID = {
    "byte_count": 134_554_378,
    "sha256": "3d85c60627de63769d0f0fc0bf5ec781c77d50468673dab466d8bbe28089e547",
}
INVENTORY_ID = {
    "byte_count": 15_490_091,
    "sha256": "46b923ad046a2c980f60a6d2d6fc16f9415c7cfe1787893c2078c2263091821f",
}
WORK_TOTALS = {
    "cells": 560,
    "wake_updates": 13_440,
    "applied_replay_updates": 1_724,
    "rejected_executed_replay_updates": 46,
    "executed_optimizer_updates": 15_210,
    "guarded_attempts": 770,
    "guard_evaluations": 1_540,
    "guard_examples": 28_320,
    "retained_array_bytes_before_copies": 46_080,
}
DECLARATIONS: _Row = {
    "schema_id": "p610_complete_original_retention_costs_v1",
    "original_training_result_identity": TRAINING_ID,
    "original_resource_inventory_identity": INVENTORY_ID,
    "original_P6_10_acceptance_complete": False,
    "new_measurement_training_or_final_access": False,
    "scope": {
        "storage": "owned_model_arrays_plus_one_shared_FIFO_per_context_at_each_named_stage_before_copies_not_process_RSS",
        "stages_are_separate_checkpoints_not_additive_live_memory": True,
        "checkpoint_copy_bytes_measured": False,
        "per_arm_RSS_measured": False,
        "null_view_policy": "preserve_null_derive_zero_only_from_closed_original_baseline_or_explicit_empty_disabled_state",
        "sample_values_reopened": False,
    },
    "coverage": {
        "cells": 560,
        "checkpoints": 1680,
        "contexts": 60,
        "stage_contexts": 180,
        "projection_gaps_resolved": 300,
        "retention_status_counts": {
            "not_applicable": 870,
            "disabled": 210,
            "configured_empty": 200,
            "retained": 400,
        },
        "owned_array_pairs": 3200,
    },
    "stage_totals": {
        stage: {
            "owned_array_bytes": 0 if stage == "initial" else 38_400,
            "shared_fifo_array_bytes": 0 if stage == "initial" else 7680,
            "owned_plus_shared_array_bytes_before_copies": 0 if stage == "initial" else 46_080,
        }
        for stage in ("initial", "after_a", "after_b")
    },
}


def _check(row: _Row, **expected: Any) -> None:
    for key, value in expected.items():
        if _canonical(row[key]) != _canonical(value):
            raise ValueError(f"historical retention declaration differs: {key}")


def _validate_provenance(ledger: _Row) -> None:
    provenance = ledger["provenance"]
    _check(
        provenance,
        validation_scope="current_source_bound_two_complete_unchanged_original_training_readers_and_full_retention_projection",
        complete_original_training_readers=2,
        new_measurement_training_or_final_access=False,
        source_map_sha256=SOURCE_MAP_SHA256,
    )
    sources = provenance["source_sha256"]
    if (
        len(sources) != SOURCE_COUNT
        or sha256(_canonical(sources).encode()).hexdigest() != SOURCE_MAP_SHA256
    ):
        raise ValueError("historical retention source digest differs")
    inputs = provenance["inputs"]
    _check(inputs, inventory_handoff=HANDOFF_ID)
    for suffix, item in zip(("", "-repeat"), inputs["inventory_files"], strict=True):
        _check(item, directory=f"artifacts/runs/p610-resource-inventory{suffix}")
        _check(item["files"], result=INVENTORY_ID)

    references = provenance["training_references"]
    _check(
        references,
        schema_id="p67_confirmation_scoring_train_references_v1",
        training_cost_facts_reference_sha256=TRAINING_ID["sha256"],
        final_release_authorized=False,
        confirmation_source_constructed=False,
        outer_selection_scored=False,
        final_released=False,
    )
    for name, bundle in zip(("canonical", "repeat"), references["bundles"], strict=True):
        _check(bundle, complete_readback=True, work=ledger["work"])
        _check(bundle["files"], result=TRAINING_ID)
        _check(
            bundle["reference"],
            name=name,
            result_bytes=TRAINING_ID["byte_count"],
            result_sha256=TRAINING_ID["sha256"],
        )


def _validate_work(ledger: _Row) -> None:
    work = ledger["work"]
    _check(work, totals=WORK_TOTALS)
    order = ((name, seed, len(arms)) for name, (seeds, arms) in FAMILIES.items() for seed in seeds)
    groups = zip(order, ledger["contexts"], work["by_seed"], strict=True)
    peak = 0
    for (family, seed, cells), context, group in groups:
        _check(context, family=family, seed=seed)
        for key in (*WORK_TOTALS, "maximum_transient_width"):
            if type(group[key]) is not int or group[key] < 0:
                raise ValueError("invalid historical work count")
        peak = max(peak, group["maximum_transient_width"])
        retained = context["stages"]["after_b"]["owned_plus_shared_array_bytes_before_copies"]
        _check(
            group,
            family=family,
            seed=seed,
            cells=cells,
            wake_updates=24 * cells,
            guard_evaluations=2 * group["guarded_attempts"],
            executed_optimizer_updates=group["wake_updates"]
            + group["applied_replay_updates"]
            + group["rejected_executed_replay_updates"],
            retained_array_bytes_before_copies=retained,
        )
    _check(work, maximum_transient_width=peak)
    for key, total in WORK_TOTALS.items():
        if sum(group[key] for group in work["by_seed"]) != total:
            raise ValueError("historical work total differs")


def _admit(bodies: dict[str, bytes]) -> bytes:
    if type(bodies) is not dict or bodies.keys() != PINS.keys():
        raise ValueError("expected both complete retention ledgers")
    for name, (size, digest) in PINS.items():
        raw = bodies[name]
        if type(raw) is not bytes or len(raw) != size or sha256(raw).hexdigest() != digest:
            raise ValueError("historical retention bytes differ")
    original, repeat = PINS
    if bodies[original] != bodies[repeat]:
        raise ValueError("historical retention repeat differs")
    return bodies[original]


def build_view(bodies: dict[str, bytes]) -> _Row:
    """Decode once after checking both files. Expose no training or sample records."""
    raw = _admit(bodies)
    try:
        ledger = _decode(raw)
        if ledger.keys() != DECLARATIONS.keys() | {"rows", "contexts", "work", "provenance"}:
            raise ValueError("unexpected historical retention fields")
        _check(ledger, **DECLARATIONS)
        _validate_work(ledger)
        _validate_provenance(ledger)
        rows, contexts = project_rows(ledger)
    except (KeyError, IndexError, TypeError, AttributeError, RecursionError, OverflowError) as exc:
        raise ValueError("malformed historical retention ledger") from exc

    scope = {
        key: ledger[key]
        for key in (
            "schema_id",
            "original_training_result_identity",
            "original_resource_inventory_identity",
            "original_P6_10_acceptance_complete",
            "new_measurement_training_or_final_access",
        )
    }
    scope.update(ledger["scope"], source_map_sha256=SOURCE_MAP_SHA256)
    return {
        "pins": {k: {"bytes": size, "sha256": digest} for k, (size, digest) in PINS.items()},
        "scope": scope,
        "coverage": ledger["coverage"],
        "stage_totals": ledger["stage_totals"],
        "rows": rows,
        "contexts": contexts,
    }
