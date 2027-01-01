"""Public view of the pinned P6.10a inventory and four original process records."""

from __future__ import annotations

from hashlib import sha256
import json
import math
from typing import Any

from src.app.historical_resource_rows import validate_rows

_Row = dict[str, Any]
_FIRST = "p610-resource-inventory/resource-inventory.result.json"
_REPEAT = "p610-resource-inventory-repeat/resource-inventory.result.json"
PINS = dict.fromkeys(
    (_FIRST, _REPEAT),
    (15_490_091, "46b923ad046a2c980f60a6d2d6fc16f9415c7cfe1787893c2078c2263091821f"),
)
_BRANCHES = ("rows", "contexts", "coverage", "work", "measurement_gaps", "field_contract")

# Frozen scope and textual labels from the original resource producer. Preserve
# historical follow-up references even where a later presentation closed them.
_DECLARATIONS: _Row = {
    "schema_id": "p610_complete_original_resource_inventory_v1",
    "input_identities": {
        "cost_inspection": {
            "sha256": "214ce7ad00f61ca1aac8f85ad1381f50e9fc4235baeec59d7daf6043cc7d81dd",
            "byte_count": 112635395,
        },
        "confirmation_report": {
            "byte_count": 7537678,
            "sha256": "363ed97dba808281d13224526b4b36614ae452188cade256992b530b6ab03088",
        },
        "complete_cost_projection": {
            "sha256": "42bbe9049ddd863cf8daa7cca0dc4d62bd26ba9f1be5f7ae05be300107e27868",
            "byte_count": 103705403,
        },
    },
    "field_contract": {
        "wall_time": "individual_arm_wall_time_unmeasured_four_distinct_original_whole_process_audits_recorded",
        "wake_updates": "original_per_arm_counter_and_live_aggregate_including_rejected_replay",
        "latent_iterations": "formula_based_wake_applied_and_rejected_replay_counts_not_CPU_or_FLOP_profiling",
        "replay_exposure": "original_applied_presentations_distinct_committed_ids_and_separate_shared_supply",
        "sleep_guard_overhead": "attempts_prediction_calls_and_examples_recorded_isolated_duration_unmeasured",
        "peak_memory": "four_original_sampled_process_RSS_segments_not_per_arm_or_continuous_peak",
        "replay_bytes": "individual_owned_fields_when_available_group_FIFO_and_owned_arrays_before_copies_not_RSS",
        "initial_final_peak_parameters": "actual_three_checkpoint_capacities_and_derived_transient_peak_geometry",
        "parameter_history": "every_available_checkpoint_epoch_and_transaction_point_not_continuous_time_series",
        "outcome_against_compute_memory": "separate_P6_10b_unfinished_no_composite_winner",
    },
    "measurement_gaps": {
        "per_arm_wall_RSS_and_isolated_sleep_guard_duration": "unmeasured_original_whole_process_scope_cannot_be_divided_by_arm_count_any_new_measurement_requires_prospective_protocol",
        "continuous_parameter_history": "only_named_original_checkpoint_epoch_transaction_points_available_do_not_infer_unrecorded_time_samples",
        "per_arm_owned_retention_when_absent_from_raw_method": "use_exact_group_storage_and_original_checkpoint_proof_do_not_allocate_group_bytes_by_arm_count",
        "accuracy_forgetting_against_cost": "P6.10b_must_present_all_original_outcomes_against_this_scoped_inventory_without_a_composite_winner",
    },
    "replication": "distinct_original_contexts_once_repeats_do_not_add_work_or_seed_replications",
    "validation_scope": "pure_original_declared_resource_inventory_only_not_current_file_source_or_execution_proof",
    "new_measurement_training_or_final_access": False,
    "original_P6_10_acceptance_complete": False,
}
_COVERAGE = {
    "cells": 560,
    "checkpoint_capacities": 1680,
    "shared_contexts": 60,
    "resource_fields": 12880,
    "run_resource_segments": 4,
    "status_counts": {"measured": 1940, "derived": 8960, "unmeasured": 1980},
    "parameter_history_points": 25400,
    "shared_FIFO_bytes_across_distinct_contexts": 7680,
    "owned_array_bytes_across_distinct_contexts_before_copies": 38400,
    "per_arm_timing_or_RSS_measured": False,
}
_TOTALS = {
    "cells": 560,
    "wake_updates": 13440,
    "applied_replay_updates": 1724,
    "rejected_executed_replay_updates": 46,
    "executed_optimizer_updates": 15210,
    "guarded_attempts": 770,
    "guard_evaluations": 1540,
    "guard_examples": 28320,
    "retained_array_bytes_before_copies": 46080,
}
_OBSERVED_UPDATES = {
    "attempted_updates": 15210,
    "executed_updates": 15210,
    "by_model_kind": {"backprop": 3708, "pc": 3948, "circadian": 7554},
}

# Source order: train, train repeat, scored, scored repeat. Compare durations
# at the published precision, retaining the full recorded observations below.
_AUDITS = [
    {
        "byte_count": 35_826,
        "sha256": "ff308e7a4b72e7e5ffa4c182223825d4b6e5f3f5768a7c7abf81c26cade9a0e0",
    },
    {
        "byte_count": 35_826,
        "sha256": "d1f461e1c21e6d0721102ba13349f6156d625cfa761399e09a0409e83047d01a",
    },
    {
        "byte_count": 1_039_853,
        "sha256": "b53bfea96cdcf8c903311f94ac714fe4f2b4d19fa8b0775cfbd0f2d257fcd01f",
    },
    {
        "byte_count": 1_039_852,
        "sha256": "76688d9eff2018dda2918192f6b7aeb8efc82c806d75d94abdf5d4a53a71c36d",
    },
]
_OBSERVATIONS = [
    ("44.2459790", "32.5046013", 44978176, 462_479_360, 32315),
    ("44.6588728", "32.6507508", 44769280, 462_348_288, 32319),
    ("71.0737686", "68.5221003", 47513600, 234_356_736, 45855),
    ("70.6688824", "68.2845622", 47288320, 234_295_296, 45838),
]
_SEGMENT_LABEL = "original_whole_process_segment_including_training_validation_and_for_scored_run_final_evaluation_not_per_arm"
_RSS_REASON = "sampled_absolute_process_segment_not_continuous_peak_or_isolated_model_storage"
_PROVENANCE_SCOPE = "current_source_bound_complete_saved_cost_report_audit_preservation_and_inventory_reconstruction_with_recorded_original_reader_authority_not_new_scientific_readback"


def _compact(item: object) -> bytes:
    return json.dumps(
        item, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")


def _same(observed: Any, declared: Any, label: str) -> None:
    # Preserve the original distinction between JSON booleans, counts and fractions.
    if _compact(observed) != _compact(declared):
        raise ValueError(f"historical inventory {label} differs")


def _unique(pairs: list[tuple[str, Any]]) -> _Row:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate inventory field")
    return row


def _finite(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("nonfinite inventory number")
    return value


def _decode(raw: bytes) -> _Row:
    body = json.loads(
        raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite
    )
    if type(body) is not dict:
        raise ValueError("expected inventory object")
    return body


def _boundary(body: _Row) -> None:
    if body.keys() != _DECLARATIONS.keys() | {
        "rows",
        "contexts",
        "work",
        "coverage",
        "provenance",
        "run_resources",
    }:
        raise ValueError("incomplete or unknown inventory fields")
    _same(
        {key: body[key] for key in _DECLARATIONS},
        _DECLARATIONS,
        "original schema, identities or limits",
    )
    _same(body["coverage"], _COVERAGE, "recorded coverage")
    work = body["work"]
    if work.keys() != {"by_seed", "totals", "maximum_transient_width"}:
        raise ValueError("unexpected original work scope")
    _same(work["totals"], _TOTALS, "recorded work totals")
    _same(work["maximum_transient_width"], 14, "transient width")

    # Check the historical reader declaration without copying its source map,
    # environment-specific inputs or validation claim into public derivatives.
    proof = body["provenance"]
    if (
        proof.keys()
        != {
            "validation_scope",
            "source_sha256",
            "source_map_sha256",
            "inputs",
            "complete_saved_cost_inspections_read",
            "new_measurement_training_or_final_access",
        }
        or proof["validation_scope"] != _PROVENANCE_SCOPE
        or type(proof["complete_saved_cost_inspections_read"]) is not int
        or proof["complete_saved_cost_inspections_read"] != 2
        or proof["new_measurement_training_or_final_access"] is not False
        or type(proof["inputs"]) is not dict
        or not proof["inputs"]
        or type(proof["source_sha256"]) is not dict
        or not proof["source_sha256"]
        or proof["source_map_sha256"] != sha256(_compact(proof["source_sha256"])).hexdigest()
    ):
        raise ValueError("invalid historical resource provenance")


def _seconds(label: str, pointer: str, observed: float) -> _Row:
    if type(observed) is not float or format(observed, ".7f") != label:
        raise ValueError("original process duration differs")
    return {"value": observed, "unit": "seconds", "status": "measured", "source_pointer": pointer}


def _segment(index: int, record: _Row) -> _Row:
    kind = "train" if index < 2 else "scored"
    repeat = index % 2 == 1
    stem = f"p67-confirmation-{kind}" + ("-repeat" if repeat else "")
    elapsed, worker, start, peak, samples = _OBSERVATIONS[index]
    memory = record["sampled_RSS"]["value"]
    pid = memory["pid"]
    if type(pid) is not int or pid < 1:
        raise ValueError("invalid process declaration")
    public_rss: _Row = {
        "value": {
            "start_bytes": start,
            "peak_bytes": peak,
            "sample_count": samples,
            "interval_seconds": 0.005,
        },
        "unit": "RSS_bytes_and_seconds",
        "status": "measured",
        "source_pointer": "/process_rss",
        "reason": _RSS_REASON,
    }
    public: _Row = {
        "kind": kind,
        "repeat": repeat,
        "audit_identity": _AUDITS[index].copy(),
        "scope": _SEGMENT_LABEL,
        "wall_time": _seconds(elapsed, "/elapsed_seconds", record["wall_time"]["value"]),
        "worker_time": _seconds(worker, "/worker_elapsed_seconds", record["worker_time"]["value"]),
        "sampled_RSS": public_rss,
        "observed_optimizer_updates": record["observed_optimizer_updates"],
    }
    _same(public["observed_optimizer_updates"], _OBSERVED_UPDATES, "optimizer observations")
    # Only these two private fields are admitted in the stored schema. Neither
    # is selected by the public allowlist, including on the nested RSS object.
    _same(
        record,
        {
            **public,
            "audit_path": f"artifacts/runs/{stem}/confirmation-{kind}.audit.json",
            "sampled_RSS": {**public_rss, "value": {**public_rss["value"], "pid": pid}},
        },
        "whole-process segment",
    )
    return public


def build_view(bodies: dict[str, bytes]) -> dict[str, Any]:
    """Bind both complete byte identities before decoding the common inventory once."""
    if type(bodies) is not dict or bodies.keys() != PINS.keys():
        raise ValueError("expected both resource inventory files")
    for name, (size, digest) in PINS.items():
        raw = bodies[name]
        if type(raw) is not bytes or len(raw) != size or sha256(raw).hexdigest() != digest:
            raise ValueError("historical inventory byte pin differs")
    if bodies[_FIRST] != bodies[_REPEAT]:
        raise ValueError("historical inventory repeat differs")
    try:
        body = _decode(bodies[_FIRST])
        _boundary(body)
        runs = body["run_resources"]
        if type(runs) is not list or len(runs) != 4:
            raise ValueError("expected four original process segments")
        projected = [_segment(i, row) for i, row in enumerate(runs)]
        validate_rows(body)
        branches = {name: body[name] for name in _BRANCHES}
        digests = {name: sha256(_compact(value)).hexdigest() for name, value in branches.items()}
    except (TypeError, AttributeError, KeyError, IndexError, OverflowError, RecursionError):
        raise ValueError("malformed historical inventory") from None
    return {
        **branches,
        "run_resources": projected,
        "pins": {name: {"bytes": size, "sha256": digest} for name, (size, digest) in PINS.items()},
        "scope": {
            "schema_id": "p610_historical_resources_view_v1",
            "historical_only": True,
            "source_schema_id": body["schema_id"],
            "source_branch_sha256": digests,
            "input_identities": body["input_identities"],
            "replication": body["replication"],
            "validation_scope": body["validation_scope"],
            "new_measurement_training_or_final_access": False,
            "original_P6_10_acceptance_complete": False,
        },
    }
