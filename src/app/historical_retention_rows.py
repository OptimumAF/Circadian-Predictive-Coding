"""Validate P6.10b1 checkpoint declarations and expose only named storage facts."""

from __future__ import annotations

from collections import Counter
import json
import re
from typing import Any

from src.app.historical_matrix_rows import FAMILIES

_Row = dict[str, Any]
STAGES = ("initial", "after_a", "after_b")
_SHARED = {"replay", "schedule", "combined", "parent"}
_CPC = "src.core.circadian_predictive_coding.CircadianPredictiveCodingNetwork"
_PARENT = "src.core.controlled_parent_selection.ParentControlledCircadianNetwork"
_BP = "src.core.backprop_mlp.BackpropMLP"
_PC = "src.core.predictive_coding.PredictiveCodingNetwork"
_REASON = {
    "not_applicable": "closed_baseline_state_has_no_owned_replay_buffer",
    "disabled": "original_circadian_zero_memory_state_no_retention_budget",
    "configured_empty": "original_configured_empty_view",
    "retained": "original_owned_array_proof",
}
_OWNED_FIELDS = {"_replay_updates", "_replay_memory"}
_CONFIGURED_FIELDS = _OWNED_FIELDS | {
    "_replay_retention_budget",
    "_replay_retention_policy",
    "_replay_observed_ids",
    "_replay_duplicate_ids",
    "_replay_duplicate_occurrences",
    "_replay_exposed_ids",
    "_replay_exposure_updates",
}


def _check(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(f"historical retention {reason} differs")


def _shape(row: _Row, keys: str) -> None:
    _check(type(row) is dict and row.keys() == set(keys.split()), "field set")


def _same(actual: object, expected: object, label: str) -> None:
    # JSON counters must not accept booleans or floating substitutes.
    _check(
        json.dumps(actual, sort_keys=True, allow_nan=False)
        == json.dumps(expected, sort_keys=True, allow_nan=False),
        label,
    )


def _digest(value: str) -> None:
    _check(
        type(value) is str and bool(re.fullmatch(r"[0-9a-f]{64}", value)), "private digest shape"
    )


def _ids(values: list[str]) -> set[str]:
    _check(type(values) is list, "private ID declaration")
    for value in values:
        _digest(value)
    _check(len(set(values)) == len(values), "duplicate private ID")
    return set(values)


def _shared(family: str, stage: str, base: str, ids: list[str]) -> _Row:
    if family not in _SHARED or stage == "initial":
        return {
            "sample_order_ids": [],
            "example_count": 0,
            "array_bytes": 0,
            "measurement_status": "derived",
            "reason": "no_shared_FIFO_in_original_family"
            if family not in _SHARED
            else "original_shared_FIFO_constructor_empty_before_first_wake",
            "json_pointer": f"{base}/{stage}",
            "protocol_source_references": []
            if family not in _SHARED
            else [
                "src/core/shared_replay_schedule.py:SharedReplayBuffer.__init__",
                "src/app/continual_confirmation_training.py:_train_a",
            ],
        }
    collection = "boundaries" if family == "replay" else "opportunities"
    position = (
        (2 if stage == "after_a" else 5)
        if family == "replay"
        else (11 if stage == "after_a" else 23)
    )
    _check(len(_ids(ids)) == 8, "shared FIFO supply")
    return {
        "sample_order_ids": ids,
        "example_count": len(ids),
        "array_bytes": 192,
        "measurement_status": "measured",
        "reason": "original_stage_last_shared_FIFO_record",
        "json_pointer": f"{base}/legacy_train_facts/{collection}/{position}",
        "protocol_source_references": [],
    }


def _memory(fields: _Row, pointer: str, ids: list[str], configured: bool) -> None:
    _check(
        fields.keys() == (_CONFIGURED_FIELDS if configured else _OWNED_FIELDS), "ownership fields"
    )
    pointers = set()
    owner = pointer + "/state/fields/state/dict/"
    for item in fields.values():
        _shape(item, "value json_pointer")
        path = item["json_pointer"]
        _check(
            re.fullmatch(re.escape(owner) + r"(?:0|[1-9][0-9]*)/1", path) is not None,
            "state field pointer",
        )
        pointers.add(path)
    _check(len(pointers) == len(fields), "duplicate state pointer")
    state = {key: entry["value"] for key, entry in fields.items()}
    updates = state["_replay_updates"]
    _check(type(updates) is int and updates >= 0, "replay updates")
    memory = state["_replay_memory"]
    _shape(memory, "deque maxlen")
    if not configured:
        _same(memory, {"deque": [], "maxlen": 0}, "disabled deque")
        return
    _check(
        memory["maxlen"] is None
        and type(memory["deque"]) is list
        and len(memory["deque"]) == len(ids),
        "configured deque",
    )
    _same(
        state["_replay_retention_budget"],
        {
            "dataclass": "src.core.circadian_predictive_coding.ReplayRetentionBudget",
            "fields": {"max_examples": 8, "max_bytes": 192},
        },
        "retention budget",
    )
    _same(
        state["_replay_retention_policy"],
        {
            "dataclass": "src.core.replay_retention.ReplayRetentionPolicy",
            "fields": {"name": "recent_fifo", "seed": None},
        },
        "retention policy",
    )
    supplies = []
    for tag in ("observed", "exposed", "duplicate"):
        encoded = state[f"_replay_{tag}_ids"]
        _shape(encoded, "set")
        members = encoded["set"]
        supplies.append(_ids(members))
        _check(members == sorted(members), "canonical owner set order")
    observed, exposed, duplicate = supplies
    _check(
        set(ids) <= observed and exposed <= observed and duplicate <= observed, "retention supply"
    )
    occurrences = state["_replay_duplicate_occurrences"]
    _check(type(occurrences) is int and occurrences >= 0, "duplicate occurrences")
    _same(state["_replay_exposure_updates"], updates, "replay exposure counter")


def _proofs(memory: _Row, proofs: list[_Row]) -> None:
    for index, (item, proof) in enumerate(zip(memory["value"]["deque"], proofs, strict=True)):
        _shape(item, "dataclass fields")
        _check(
            item["dataclass"] == "src.core.circadian_predictive_coding.ReplaySnapshot",
            "snapshot type",
        )
        data = item["fields"]
        _shape(data, "input_batch target_batch priority positive_fraction")
        priority, fraction = data["priority"], data["positive_fraction"]
        _check(
            type(priority) in (int, float)
            and 0 <= priority <= 1
            and type(fraction) in (int, float)
            and fraction in (0, 1),
            "row diagnostics",
        )
        expected: _Row = {"deque_index": index}
        base = f"{memory['json_pointer']}/deque/{index}/fields"
        for part, columns, size in (("input", 2, 16), ("target", 1, 8)):
            field = f"{part}_batch"
            array = data[field]
            _shape(array, "array_dtype shape bytes_sha256")
            _digest(array["bytes_sha256"])
            _same(array["shape"], [1, columns], "proof geometry")
            _check(array["array_dtype"] == "<f8", "proof dtype")
            expected[f"{part}_array"] = array
            expected[f"{part}_array_bytes"] = size
            expected[f"{part}_json_pointer"] = f"{base}/{field}"
        _same(proof, expected, "ordered array pair or pointer")


def _model(family: str, arm: str) -> str:
    if arm.startswith("backprop"):
        return _BP
    if arm == "ordinary_pc" or arm.startswith("pc_"):
        return _PC
    return _PARENT if family == "parent" and arm.endswith("_growth") else _CPC


def _checkpoint(point: _Row, model: str, shared: bool, pointer: str, ids: list[str]) -> _Row:
    identity = point["checkpoint_identity"]
    _shape(identity, "byte_count sha256")
    _digest(identity["sha256"])
    _check(type(identity["byte_count"]) is int and identity["byte_count"] > 0, "checkpoint size")
    _digest(point["state_sha256"])
    _digest(point["parameter_sha256"])
    fields = point["owned_state_fields"]
    proofs = point["owned_array_fingerprints"]
    view = point["retention"]
    _check(type(proofs) is list and type(fields) is dict, "checkpoint facts")
    if model in (_BP, _PC):
        status = "not_applicable"
        _check(view is None and not fields and not proofs, "closed baseline")
    else:
        _memory(fields, pointer, ids, shared)
        if not shared:
            status = "disabled"
            _check(view is None and not proofs, "disabled buffer")
        else:
            status = "retained" if ids else "configured_empty"
            _same(
                view,
                {
                    "sample_ids": sorted(ids),
                    "example_count": len(ids),
                    "retained_bytes": 24 * len(ids),
                },
                "shared and owned views",
            )
            _proofs(fields["_replay_memory"], proofs)
    owned = 24 * len(proofs)
    _same(
        point,
        {
            "checkpoint_json_pointer": pointer,
            "checkpoint_identity": identity,
            "model_type": model,
            "state_sha256": point["state_sha256"],
            "parameter_sha256": point["parameter_sha256"],
            "retention_json_pointer": pointer + "/retention",
            "retention": view,
            "retention_status": status,
            "retention_reason": _REASON[status],
            "owned_array_bytes": owned,
            "owned_array_bytes_status": "derived",
            "owned_array_bytes_unit": "array_bytes",
            "owned_array_bytes_scope": "individual_owned_input_target_arrays_at_named_checkpoint_before_copies_excludes_shared_FIFO_and_process_RSS",
            "owned_state_fields": fields,
            "owned_array_fingerprints": proofs,
            "sample_identity_scope": "original_sorted_content_ID_view_and_ordered_array_fingerprints_no_new_sample_values_or_content_ID_rehash",
        },
        "checkpoint contract",
    )
    return {
        "retention_status": status,
        "retention_view_null": view is None,
        "owned_array_bytes": owned,
    }


def _inventory(field: _Row, index: int, family: str, final: _Row) -> _Row:
    # The old schedule projection recorded even baseline zeros. Earlier raw
    # replay arms can have retained arrays and a missing original field.
    measured = family == "schedule" or (
        family in {"combined", "parent"} and final["retention_status"] == "retained"
    )
    status = "measured" if measured else "unmeasured"
    value = final["owned_array_bytes"] if measured else None
    _same(
        field,
        {
            "value": value,
            "status": status,
            "unit": "array_bytes",
            "scope": "individual_arm_owned_retention_before_copies_excludes_shared_FIFO"
            if measured
            else "individual_arm_original_training",
            "reason": "original_owned_retention_field_not_process_RSS"
            if measured
            else "per_arm_owned_retention_not_present_in_this_raw_method_projection_use_exact_group_work_and_original_checkpoint_proof",
            "source_pointers": [f"/cost_references/projection/cells/{index}/method_facts"],
        },
        "prior field",
    )
    return {"status": status, "value": value}


def _context(group: _Row, index: int, family: str, seed: int) -> _Row:
    _shape(group, "family seed training_context_json_pointer roles_json_pointer roles stages")
    base = f"/seed_results/{index}"
    _check(
        group["family"] == family
        and type(group["seed"]) is int
        and group["seed"] == seed
        and group["training_context_json_pointer"] == base
        and group["roles_json_pointer"] == base + "/roles"
        and type(group["roles"]) is list,
        "context order or links",
    )
    stages = group["stages"]
    _check(stages.keys() == set(STAGES), "context stages")
    public: _Row = {}
    for stage, record in stages.items():
        _shape(
            record,
            "owned_array_bytes shared_fifo_array_bytes owned_plus_shared_array_bytes_before_copies shared_fifo",
        )
        fifo = record["shared_fifo"]
        ids = fifo["sample_order_ids"]
        _same(fifo, _shared(family, stage, base, ids), "shared FIFO checkpoint")
        public[stage] = {
            "shared_fifo_array_bytes": fifo["array_bytes"],
            "shared_fifo_example_count": fifo["example_count"],
            "owned_array_bytes": 0,
        }
    return public


def _project(ledger: _Row) -> tuple[list[_Row], list[_Row]]:
    rows: list[_Row] = []
    contexts: list[_Row] = []
    counts: Counter[str] = Counter()
    gaps = 0
    pairs = 0
    grouped = iter(ledger["contexts"])
    cells = iter(ledger["rows"])
    for family, (seeds, arms) in FAMILIES.items():
        for seed in seeds:
            index = len(contexts)
            group = next(grouped)
            stages = _context(group, index, family, seed)
            base = f"/seed_results/{index}"
            for arm in arms:
                row = next(cells)
                _shape(
                    row, "family seed arm roles_json_pointer checkpoints original_inventory_field"
                )
                _check(
                    row["family"] == family
                    and type(row["seed"]) is int
                    and row["seed"] == seed
                    and row["arm"] == arm
                    and row["roles_json_pointer"] == base + "/roles",
                    "cell order or link",
                )
                points = row["checkpoints"]
                _check(points.keys() == set(STAGES), "checkpoint coverage")
                checked: _Row = {}
                for stage in STAGES:
                    shared = group["stages"][stage]["shared_fifo"]
                    fact = _checkpoint(
                        points[stage],
                        _model(family, arm),
                        family in _SHARED,
                        f"{base}/{stage}/{arm}",
                        shared["sample_order_ids"],
                    )
                    counts[fact["retention_status"]] += 1
                    pairs += len(points[stage]["owned_array_fingerprints"])
                    stages[stage]["owned_array_bytes"] += fact["owned_array_bytes"]
                    checked[stage] = fact
                field = _inventory(
                    row["original_inventory_field"], len(rows), family, checked["after_b"]
                )
                gap = field["value"] is None
                gaps += int(gap)
                rows.append(
                    {
                        "family": family,
                        "seed": seed,
                        "arm": arm,
                        "context_index": index,
                        "original_inventory_gap": gap,
                        "original_inventory_field": field,
                        "checkpoints": checked,
                    }
                )
            for stage, summary in stages.items():
                total = summary["owned_array_bytes"] + summary["shared_fifo_array_bytes"]
                summary["owned_plus_shared_array_bytes_before_copies"] = total
                expected = {k: v for k, v in summary.items() if k != "shared_fifo_example_count"}
                source = group["stages"][stage]
                _same({k: source[k] for k in expected}, expected, "group counters")
            contexts.append(
                {"family": family, "seed": seed, "context_index": index, "stages": stages}
            )
    _check(
        len(contexts) == len(ledger["contexts"]) and len(rows) == len(ledger["rows"]),
        "surplus records",
    )
    _same(
        ledger["coverage"],
        {
            "cells": len(rows),
            "checkpoints": 3 * len(rows),
            "contexts": len(contexts),
            "stage_contexts": 3 * len(contexts),
            "projection_gaps_resolved": gaps,
            "retention_status_counts": dict(counts),
            "owned_array_pairs": pairs,
        },
        "complete count coverage",
    )
    _same(
        ledger["stage_totals"],
        {
            stage: {
                key: sum(c["stages"][stage][key] for c in contexts)
                for key in (
                    "owned_array_bytes",
                    "shared_fifo_array_bytes",
                    "owned_plus_shared_array_bytes_before_copies",
                )
            }
            for stage in STAGES
        },
        "reported stage totals",
    )
    return rows, contexts


def project_rows(ledger: _Row) -> tuple[list[_Row], list[_Row]]:
    """Expose arm bytes and one shared FIFO per context at separate recorded stages."""
    try:
        return _project(ledger)
    except (
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        OverflowError,
        StopIteration,
        RecursionError,
    ):
        raise ValueError("malformed historical retention ledger") from None
