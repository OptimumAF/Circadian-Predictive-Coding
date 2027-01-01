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

# Published in docs/p69-confirmation-matrix.md and docs/p67-confirmation-scoring-readback.md.
# The scope pin matches SCOPE_ID in continual_findings_development.
SOURCE_MAP_SHA256 = "4885420a055a3d23f852baddcd32fcc23416c614d33cd30091ac5f543cca7f92"
SCORING_MANIFEST_SHA256 = "76cf873e5942a661bdb76e6fd7f28fc490fc6b8001e2ae0ccc4afe87063a4223"
SCOPE_ID = {
    "byte_count": 119067,
    "sha256": "622feead54f155521928341151c8496c23c02a54b355b1b3b1e0f68b76c5772f",
}

# Mirror the producer's two public report references without importing its reader.
_MARKDOWN = {
    "byte_count": 2958568,
    "sha256": "c989df16853868e910bf99303470927d17c6f01ed86e5dd004d35692bf03fddc",
}
REPORT_FILES = [
    {
        "directory": "artifacts/runs/p611-confirmation-report",
        "files": {
            "request": {
                "byte_count": 26104,
                "sha256": "57db44ded2fdc9a0011dac61ac8f0b11e55f6e831df21215ba2f98003054aff7",
            },
            "result": _DECLARATIONS["report_identity"],
            "markdown": _MARKDOWN,
            "audit": {
                "byte_count": 4474,
                "sha256": "5bd1f8d641b7658ef661ded7a633e1ce5a04026b64380215e91b1832f3585486",
            },
        },
    },
    {
        "directory": "artifacts/runs/p611-confirmation-report-repeat",
        "files": {
            "request": {
                "byte_count": 26111,
                "sha256": "4e5bb5956f4a8d35274054bf08ec5cf32349ca43e999e93c1fa6ec4d9fa1733e",
            },
            "result": _DECLARATIONS["report_identity"],
            "markdown": _MARKDOWN,
            "audit": {
                "byte_count": 4475,
                "sha256": "0d6b2fd124c7029b52d86623533c6bef5ecac51cbdffae448c8a1fe777d0a31a",
            },
        },
    },
]


def _validate_provenance(record: _Row) -> None:
    """Check the stored reader's declaration without asserting a fresh source read."""
    sources = record["source_sha256"]
    if type(sources) is not dict or len(sources) != 112:
        raise ValueError("historical matrix source coverage differs")
    encoded = json.dumps(sources, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if sha256(encoded.encode("utf-8")).hexdigest() != SOURCE_MAP_SHA256:
        raise ValueError("historical matrix source map differs")
    originals = record["inputs"]["original_inputs"]
    if type(originals) is not dict or not originals:
        raise ValueError("missing historical report inputs")
    # Whole-file pins bind the nested originals. The links below also have
    # independent tracked declarations, including each distinct request and audit.
    expected = {
        "validation_scope": "current_source_bound_complete_original_report_readback_and_stored_matrix",
        "new_training_or_final_source_access": False,
        "source_sha256": sources,
        "source_map_sha256": SOURCE_MAP_SHA256,
        "inputs": {
            "report_files": REPORT_FILES,
            "original_inputs": originals,
            "scope_identity": SCOPE_ID,
            "scoring_manifest_sha256": SCORING_MANIFEST_SHA256,
            "analysis_contract_sha256": _DECLARATIONS["analysis_contract_sha256"],
        },
    }
    if json.dumps(record, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("historical matrix provenance, report links or scope differs")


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
        declarations = {
            key: value for key, value in matrix.items() if key not in ("rows", "provenance")
        }
        # Compare JSON scalar types as well as values, including zero counts and false seals.
        if json.dumps(declarations, sort_keys=True) != json.dumps(_DECLARATIONS, sort_keys=True):
            raise ValueError("historical matrix identity, axes, coverage or scope differs")
        _validate_provenance(matrix["provenance"])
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
