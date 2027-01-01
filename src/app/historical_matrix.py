"""Historical P6.9a matrix projection from an already acquired pair of saved byte strings."""

from __future__ import annotations

from hashlib import sha256
import json
import math
from typing import Any

from src.app.historical_matrix_rows import validate_rows

_Row = dict[str, Any]
_ORIGINAL = "p69-confirmation-matrix/confirmation-matrix.result.json"
_REPEAT = "p69-confirmation-matrix-repeat/confirmation-matrix.result.json"
# Whole-file identities published in docs/p69-confirmation-matrix.md.
PINS = dict.fromkeys(
    (_ORIGINAL, _REPEAT),
    (1_973_394, "a1e968677a7ff98ee0c8b43b3ed3945aef34547d3f7c835edccc9f564d06a086"),
)

# The stored matrix points back to the entire accepted report. Preserve the
# producer's role limits separately from later publication and acceptance.
_DECLARATIONS: _Row = {
    "schema_id": "p69_complete_stored_confirmation_matrix_v1",
    "stage_axis": ["after_a", "after_b"],
    "task_axis": ["a", "b"],
    "measured_endpoint_order": ["a_after_a", "a_after_b", "b_after_b"],
    "report_identity": {
        "byte_count": 7537678,
        "sha256": "363ed97dba808281d13224526b4b36614ae452188cade256992b530b6ab03088",
    },
    "analysis_contract_sha256": "5e33ef28862bcdf9d92fe14dd6cf6b71672a2336ffd760a1214ef04666b594b1",
    "replication": {
        "unit": "source_seed_within_declared_family",
        "planned_seeds_per_vector": 10,
        "distinct_source_seeds": 50,
        "deterministic_repeat_adds_replications": False,
        "families_pooled": False,
    },
    "coverage": {
        "rows": 560,
        "matrix_slots": 2240,
        "successful_endpoints": 1680,
        "failed_endpoints": 0,
        "unmeasured_slots": 560,
        "failed_cells": 0,
        "undefined_retention_zero_denominator": 2,
        "backward_transfer_directions": {
            "positive": 241,
            "negative": 87,
            "zero": 232,
            "undefined": 0,
        },
    },
    "missing_cell_policy": "not_declared_before_task_b_arrival",
    "derived_metric_policy": "original_whole_cell_failure_and_zero_denominator_rules_unchanged",
    "transfer_scope": "descriptive_restated_backward_transfer_only_forward_transfer_unmeasured",
    "validation_scope": "complete_declared_stored_matrix_and_report_links_only_not_source_or_execution_proof",
    "new_training_or_final_source_access": False,
    "original_fully_measured_matrix_acceptance_complete": False,
}


def _unique(fields: list[tuple[str, Any]]) -> _Row:
    row = dict(fields)
    if len(row) != len(fields):
        raise ValueError("duplicate historical matrix field")
    return row


def _finite(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("nonfinite historical matrix value")
    return value


def _decode(raw: bytes) -> _Row:
    matrix = json.loads(
        raw.decode("utf-8"), object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite
    )
    if type(matrix) is not dict:
        raise ValueError("expected a historical matrix object")
    return matrix


def build_view(bodies: dict[str, bytes]) -> dict[str, Any]:
    """Bind both complete files, then admit their one common historical body."""
    if type(bodies) is not dict or bodies.keys() != PINS.keys():
        raise ValueError("expected both historical matrix files")
    for name, (size, digest) in PINS.items():
        body = bodies[name]
        if type(body) is not bytes or len(body) != size or sha256(body).hexdigest() != digest:
            raise ValueError("historical matrix byte pin differs")
    if bodies[_ORIGINAL] != bodies[_REPEAT]:
        raise ValueError("historical matrix repeat differs")

    try:
        matrix = _decode(bodies[_ORIGINAL])
        rows = matrix["rows"]
        if type(rows) is not list or len(rows) != _DECLARATIONS["coverage"]["rows"]:
            raise ValueError("incomplete historical matrix rows")
        declarations = {key: value for key, value in matrix.items() if key != "rows"}
        # Compare JSON scalar types as well as values, including zero counts and false seals.
        if json.dumps(declarations, sort_keys=True) != json.dumps(_DECLARATIONS, sort_keys=True):
            raise ValueError("historical matrix identity, axes, coverage or scope differs")
        validate_rows(matrix)
    except (AttributeError, IndexError, KeyError, OverflowError, RecursionError, TypeError) as exc:
        raise ValueError("malformed historical matrix record") from exc
    return {
        "matrix": matrix,
        "pins": {name: {"bytes": size, "sha256": digest} for name, (size, digest) in PINS.items()},
        "scope": {
            "schema_id": "p69_historical_matrix_view_v1",
            "historical_only": True,
            "new_training_or_final_source_access": False,
            "original_fully_measured_matrix_acceptance_complete": False,
            "repeat_adds_replications": False,
            "forward_transfer_measured": False,
        },
    }
