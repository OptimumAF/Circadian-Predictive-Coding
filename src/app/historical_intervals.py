"""Project only the stored P6.11 interval declarations from two pinned report bodies."""

from __future__ import annotations

from hashlib import sha256
import json
from typing import Any

from src.app.historical_factor_work import _canonical, _decode
from src.app.historical_interval_vectors import validate_vectors
from src.app.historical_matrix import SCORING_MANIFEST_SHA256, SCOPE_ID

_Row = dict[str, Any]
# docs/p611-confirmation-report.md and continual_confirmation_report_cost_binding.
PINS = {
    f"p611-confirmation-report{suffix}/confirmation-report.result.json": (
        7_537_678,
        "363ed97dba808281d13224526b4b36614ae452188cade256992b530b6ab03088",
    )
    for suffix in ("", "-repeat")
}
ANALYSIS_ID = {
    "byte_count": 1885930,
    "sha256": "9796965cef1b5e1b3604d6ba69f84d05d6e6cc1e1b7d70ec298c91ba90f47b5c",
}
CONTRACT_SHA256 = "5e33ef28862bcdf9d92fe14dd6cf6b71672a2336ffd760a1214ef04666b594b1"
SOURCE_COUNT = 106
PROVENANCE_FIELDS = {
    "scope_identity": SCOPE_ID,
    "scoring_manifest_sha256": SCORING_MANIFEST_SHA256,
    "validation_scope": "current_source_bound_complete_scored_and_original_cost_readbacks",
    "new_training_or_final_source_access": False,
}
ANALYSIS_FIELDS = {
    "cost_facts_reference_sha256": "3d85c60627de63769d0f0fc0bf5ec781c77d50468673dab466d8bbe28089e547",
    "evaluation_role": "independent_confirmation_final_test",
    "input_validation_scope": "declared_outcomes_and_pairing_only_not_source_proof",
    "distinct_source_seeds": 50,
    "primary_statement_count": 116,
    "successful_cells": 560,
    "failed_cells": 0,
    "complete": True,
}
DECLARATIONS: _Row = {
    "schema_id": "p611_complete_confirmation_seed_cost_report_v1",
    "validation_scope": "declared_full_scored_analysis_and_original_cost_join_only_not_external_proof",
    "outer_selection_scored": False,
    "cost_vector_identity": {
        "sha256": "865112555b1323aeb873521053e51cc163b142ca82a6aa4a4d72aa08b01a3383",
        "byte_count": 1608771,
    },
    "replication": {
        "unit": "source_seed_within_declared_family",
        "planned_seeds_per_vector": 10,
        "distinct_source_seeds": 50,
        "deterministic_repeat_adds_replications": False,
        "families_pooled": False,
    },
    "evaluation_totals": {
        "release_calls": 120,
        "final_role_views": 120,
        "endpoint_calls": 1680,
        "example_count": 67200,
        "successful_endpoints": 1680,
        "failed_endpoints": 0,
        "successful_cells": 560,
        "failed_cells": 0,
    },
    "coverage": {
        "cells": 560,
        "arm_vectors": 336,
        "paired_vectors": 290,
        "metric_vectors": 626,
        "seed_observations": 6260,
        "primary_contrast_statements": 116,
        "null_seed_observations": 2,
        "negative_seed_observations": 935,
        "interval_status_counts": {
            "estimated": 535,
            "zero_observed_variance": 35,
            "descriptive_only": 54,
            "incomplete_observations": 2,
        },
        "available_simultaneous_primary_intervals": 105,
        "successful_cells": 560,
        "failed_cells": 0,
    },
}


def _require(ok: bool) -> None:
    if not ok:
        raise ValueError("historical interval report mismatch")


def _digest(value: object) -> str:
    return sha256(_canonical(value).encode("ascii")).hexdigest()


def _identity(value: object) -> _Row:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("ascii")
    return {"byte_count": len(raw), "sha256": sha256(raw).hexdigest()}


def _fields(row: _Row, expected: _Row) -> None:
    _require(_canonical({k: row[k] for k in expected}) == _canonical(expected))


def _validate_links(report: _Row) -> None:
    # Reassemble the original pretty cost vector. Do not total costs anew.
    joined = report["joined_cells"]
    costs = report["cost_reference"]
    vector = {**costs, "cells": [row["cost"] for row in joined]}
    _require(_identity(vector) == report["cost_vector_identity"])
    provenance = report["provenance"]
    inputs = provenance["inputs"]
    _require(len(provenance["original_training_references"]) == 2 and len(inputs) == 9)
    for ref in provenance["original_training_references"]:
        bundle = inputs["training_bundles"][ref["name"]]
        for part in ("request", "audit", "result"):
            _require(bundle[part]["sha256"] == ref[part + "_sha256"])
        _require(ref["result_sha256"] == ANALYSIS_FIELDS["cost_facts_reference_sha256"])
    for suffix, run in zip(("", "-repeat"), report["scored_run_facts"], strict=True):
        directory = "artifacts/runs/p67-confirmation-scored" + suffix
        files = {
            k: inputs[f"{directory}/confirmation-scored.{k}.json"]
            for k in ("request", "result", "audit")
        }
        _fields(run, {"directory": directory, "files": files, "work": costs["work"]})
        _fields(run["observed_updates"], {"attempted_updates": 15210, "executed_updates": 15210})

    cells = report["analysis"]["cells"]
    endpoints = report["endpoint_evaluations"]
    roles = {(r["family"], r["seed"]): r for r in report["final_role_facts"]}
    _require(len(roles) == len(report["final_role_facts"]) == 60)
    _require(len(cells) == 560 and len(endpoints) == 1680)
    missing = {("schedule", 233, "pc_12_no_sleep"), ("parent", 373, "pc_13_off")}
    for i, (cell, row) in enumerate(zip(cells, joined, strict=True)):
        _require(_canonical(cell) == _canonical(row["outcome"]))
        key = {name: cell[name] for name in ("family", "seed", "arm")}
        _fields(row["cost"], key)
        absent = (cell["family"], cell["seed"], cell["arm"]) in missing
        retention = row["metrics"]["retention_ratio_a"]
        _require((cell["accuracy"]["a_after_a"] == 0) == absent)
        _require((retention["value"] is None) == absent)
        _require(retention["reason"] == ("zero_a_after_a" if absent else None))
        for j, name in enumerate(("a_after_a", "a_after_b", "b_after_b")):
            phase = name[0]
            role = roles[cell["family"], cell["seed"]][phase]
            _fields(role, {"phase": phase, "seed": cell["seed"], "count": 40})
            _require(role["sha256"] == cell["roles"][phase + "_sha256"])
            endpoint = endpoints[3 * i + j]
            _fields(
                endpoint,
                dict(
                    key,
                    endpoint=name,
                    checkpoint=name[-1],
                    phase=phase,
                    role_sha256=role["sha256"],
                    example_count=40,
                ),
            )
            result = endpoint["result"]
            count = result["correct_count"]
            _require(result["failure"] is None and type(count) is int and 0 <= count <= 40)


def _project(report: _Row) -> _Row:
    _fields(report, DECLARATIONS)
    contract = report["analysis_contract"]
    _require(_digest(contract) == CONTRACT_SHA256)
    provenance = report["provenance"]
    _fields(provenance, {**PROVENANCE_FIELDS, "analysis_contract_sha256": CONTRACT_SHA256})
    sources = provenance["source_sha256"]
    _require(type(sources) is dict and len(sources) == SOURCE_COUNT)
    _require(_digest(sources) == provenance["source_map_sha256"])
    analysis = report["analysis"]
    _fields(analysis, {**ANALYSIS_FIELDS, "contract_sha256": CONTRACT_SHA256})
    _require(_identity(analysis) == ANALYSIS_ID)
    _require(analysis["evaluation_role"] == contract["score_role"])
    _require(analysis["cost_facts_reference_sha256"] == contract["train_result_sha256"])
    repetition = {
        "identities": [ANALYSIS_ID, ANALYSIS_ID],
        "complete_payloads_equal": True,
        "complete_analysis_equal": True,
    }
    _require(_canonical(report["analysis_repetition"]) == _canonical(repetition))
    _validate_links(report)
    validate_vectors(report)
    families = analysis["families"]
    return {
        "pins": {k: {"bytes": n, "sha256": h} for k, (n, h) in PINS.items()},
        "scope": {
            "historical_only": True,
            "outer_selection_scored": False,
            "new_training_or_final_source_access": False,
            "families_sha256": _digest(families),
            "endpoints_sha256": _digest(report["endpoint_evaluations"]),
            "analysis_identity": report["analysis_repetition"]["identities"][0],
            "analysis_contract_sha256": CONTRACT_SHA256,
            "cost_vector_identity": report["cost_vector_identity"],
        },
        "analysis_contract": contract,
        "replication": report["replication"],
        "coverage": report["coverage"],
        "families": families,
    }


def build_view(bodies: dict[str, bytes]) -> _Row:
    """Admit both whole files before decoding their common report once."""
    _require(type(bodies) is dict and bodies.keys() == PINS.keys())
    for key, (size, digest) in PINS.items():
        raw = bodies[key]
        _require(type(raw) is bytes and len(raw) == size and sha256(raw).hexdigest() == digest)
    first, second = bodies.values()
    _require(first == second)
    try:
        return _project(_decode(first))
    except (ValueError, LookupError, TypeError, AttributeError, RecursionError, OverflowError):
        raise ValueError("invalid historical interval report") from None
