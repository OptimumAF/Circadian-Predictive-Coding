"""Bind historical publication declarations using frozen metadata only."""

from __future__ import annotations

from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import PureWindowsPath
import re
from typing import Any

from src.app import historical_intervals as report
from src.app import historical_matrix as matrix
from src.app import historical_resources as resources
from src.app import historical_retention as retention
from src.app.historical_factor_work import _canonical
from src.app.historical_p67_scoring_links import REFERENCE_REPORT_BYTES, REFERENCE_REPORT_SHA256

_Row = dict[str, Any]
_MATRIX = "derived-matrix"
_INVENTORY = "derived-resources"
_RETENTION = "derived-retention-costs"
_REPORT = "derived-confirmation-report"

# Source closures frozen in the downstream matrix and retention bindings.
SOURCES = {
    _MATRIX: (112, matrix.SOURCE_MAP_SHA256),
    _INVENTORY: (114, "3b16adb6caab2d76d537217fad6792ef8899dc431b955001fd24a85b4322b4f5"),
    _RETENTION: (retention.SOURCE_COUNT, retention.SOURCE_MAP_SHA256),
    _REPORT: (
        report.SOURCE_COUNT,
        "67063e2b13329d8fb86654cbb4acf4c4b348db0d98e1f9e7abeca5e265058517",
    ),
}


def _pin(count: int, digest: str) -> _Row:
    return {"byte_count": count, "sha256": digest}


# Training references from docs/p67-confirmation-training-results.md.
_INPUTS: _Row = {
    "training_bundles": {
        "canonical": {
            "request": _pin(
                91195, "672ec760c83ce7c423058fecd0bf535ff72734bb4bf9cf1fc4a43891c3edbdc3"
            ),
            "audit": _pin(
                35826, "ff308e7a4b72e7e5ffa4c182223825d4b6e5f3f5768a7c7abf81c26cade9a0e0"
            ),
            "result": retention.TRAINING_ID,
        },
        "repeat": {
            "request": _pin(
                91202, "2023443417597607c9a16f4cba4f5ad5fb2777ccad54d5af0783059066944456"
            ),
            "audit": _pin(
                35826, "d1f461e1c21e6d0721102ba13349f6156d625cfa761399e09a0409e83047d01a"
            ),
            "result": retention.TRAINING_ID,
        },
    }
}

# Original P6.11 report binding. No current reader is invoked.
for _directory, _files in (
    (
        "artifacts/runs/p67-confirmation-scored",
        {
            "request": {
                "sha256": "a89efeff39467c1d4c55a45707ee5f700242c26dbfd47dc100912202921e1334",
                "byte_count": 183577,
            },
            "result": {
                "sha256": "2fae14cc615b2f2bf50716ea3e930514551283b662cded84befab91e39f698a7",
                "byte_count": 1116254,
            },
            "audit": {
                "sha256": "b53bfea96cdcf8c903311f94ac714fe4f2b4d19fa8b0775cfbd0f2d257fcd01f",
                "byte_count": 1039853,
            },
        },
    ),
    (
        "artifacts/runs/p67-confirmation-scored-repeat",
        {
            "request": {
                "sha256": "c34829231ca2d1c85d0211865d920c3747a3d4ccf1121bf9d90f7ad098bf609a",
                "byte_count": 183584,
            },
            "result": {
                "sha256": "2fae14cc615b2f2bf50716ea3e930514551283b662cded84befab91e39f698a7",
                "byte_count": 1116254,
            },
            "audit": {
                "sha256": "76688d9eff2018dda2918192f6b7aeb8efc82c806d75d94abdf5d4a53a71c36d",
                "byte_count": 1039852,
            },
        },
    ),
):
    for _role, _identity in _files.items():
        _INPUTS[f"{_directory}/confirmation-scored.{_role}.json"] = _identity
for _suffix in ("", "-repeat"):
    _INPUTS[f"artifacts/runs/p611-confirmation-costs{_suffix}.json"] = _pin(
        112635395, "214ce7ad00f61ca1aac8f85ad1381f50e9fc4235baeec59d7daf6043cc7d81dd"
    )
_REPORT_LINKS = {
    "report_files": matrix.REPORT_FILES,
    "original_inputs": _INPUTS,
    "scope_identity": matrix.SCOPE_ID,
    "scoring_manifest_sha256": matrix.SCORING_MANIFEST_SHA256,
    "analysis_contract_sha256": report.CONTRACT_SHA256,
}
_SAVED = {
    **_REPORT_LINKS,
    "recorded_complete_reader_validations": {
        "artifacts/runs/p611-confirmation-cost-validation.json": {
            "byte_count": 15682,
            "sha256": "eac94f8e95144d52e389cacf61ad1351ce5b71c07eadb972cfdc8b2cec889e37",
        },
        "artifacts/runs/p611-confirmation-report-validation.json": {
            "byte_count": 17011,
            "sha256": "031f398f03115cc2967be7b4c6a571ac5d8c822910bc0bd55ce74f500495a9d8",
        },
    },
}
# docs/p610-resource-inventory.md records distinct attempt envelopes.
_INVENTORIES = [
    {
        "directory": f"artifacts/runs/p610-resource-inventory{suffix}",
        "files": {
            "result": retention.INVENTORY_ID,
            "markdown": _pin(
                2359993, "acaab45960dd448def9568a13aaa9a68d7000904973e50e9db771346e8b5b48b"
            ),
            "request": _pin(size, request),
            "audit": _pin(audit_bytes, audit),
        },
    }
    for suffix, size, request, audit_bytes, audit in (
        (
            "",
            19405,
            "d261c7dcf827b333a543b89ca7a6bde904fb86dd8d2c296831f92ffd66f1d605",
            6434,
            "06e5e64a5fc0e848e83312b3befef67b249b188ab37525041e2534118c3031e2",
        ),
        (
            "-repeat",
            19412,
            "fa1d9990f6fc136e4002b1fc2b94029380d8423eefeef96c473dc93b089439a7",
            6435,
            "4b9f288f74eeb1f0bb9376ff81f17581149ba491e38af5995fb205e2b1a5dd05",
        ),
    )
]
INPUTS = {
    _MATRIX: _REPORT_LINKS,
    _INVENTORY: _SAVED,
    _RETENTION: {
        "inventory_files": _INVENTORIES,
        "inventory_handoff": retention.HANDOFF_ID,
        "original_inventory_inputs": _SAVED,
    },
    _REPORT: _INPUTS,
}

REQUESTS: dict[str, _Row] = {
    _MATRIX: {
        "schema_id": "p69_confirmation_matrix_request_v1",
        "protocol_id": "p69_stored_confirmation_stage_task_matrix_v1",
        "validation_budget_seconds": 180,
        "inventory": {
            "rows": 560,
            "matrix_slots": 2240,
            "original_endpoints": 1680,
            "unmeasured_slots": 560,
            "complete_report_readers": 1,
        },
        "new_training_or_final_source_authorized": False,
        "new_primary_metric_or_interval_family": False,
        "original_fully_measured_matrix_acceptance_complete": False,
    },
    _INVENTORY: {
        "schema_id": "p610_resource_inventory_request_v1",
        "protocol_id": "p610_original_resource_field_scope_inventory_v1",
        "validation_budget_seconds": 120,
        "inventory": {
            "cells": 560,
            "checkpoint_capacities": 1680,
            "shared_contexts": 60,
            "original_run_audits": 4,
            "complete_saved_cost_reads": 2,
        },
        "new_measurement_training_or_final_access_authorized": False,
        "new_complete_scientific_readback_claimed": False,
        "original_P6_10_acceptance_complete": False,
    },
    _RETENTION: {
        "schema_id": "p610_retention_costs_request_v1",
        "protocol_id": "p610_original_checkpoint_owned_retention_costs_v1",
        "validation_budget_seconds": 180,
        "scope": {
            "cells": 560,
            "checkpoints": 1680,
            "contexts": 60,
            "training_readers": 2,
            "projection_gaps": 300,
        },
        "new_measurement_training_or_final_access_authorized": False,
        "original_P6_10_acceptance_complete": False,
    },
    _REPORT: {
        "schema_id": "p611_confirmation_report_request_v1",
        "protocol_id": "p611_exhaustive_confirmation_report_v1",
        "validation_budget_seconds": 180,
        "inventory": {
            "cells": 560,
            "metric_vectors": 626,
            "seed_observations": 6260,
            "primary_statements": 116,
            "scored_runs": 2,
            "seeds_per_vector": 10,
            "distinct_source_seeds": 50,
        },
        "new_training_or_final_source_authorized": False,
        "outer_selection_scored": False,
        "scope_identity": matrix.SCOPE_ID,
        "analysis_contract_sha256": report.CONTRACT_SHA256,
        "scoring_manifest_sha256": matrix.SCORING_MANIFEST_SHA256,
        "cost_vector_identity": report.DECLARATIONS["cost_vector_identity"],
    },
}
AUDITS: dict[str, _Row] = {
    _MATRIX: {
        "schema_id": "p69_confirmation_matrix_audit_v1",
        "protocol_id": REQUESTS[_MATRIX]["protocol_id"],
        "status": "completed",
        "validation_scope": "bound_complete_stored_matrix_and_artifact_readback",
        "new_training_or_final_source_access": False,
        "original_fully_measured_matrix_acceptance_complete": False,
        "coverage": matrix._DECLARATIONS["coverage"],
        "report_identity": matrix._DECLARATIONS["report_identity"],
    },
    _INVENTORY: {
        "schema_id": "p610_resource_inventory_audit_v1",
        "protocol_id": REQUESTS[_INVENTORY]["protocol_id"],
        "status": "completed",
        "validation_scope": "complete_current_saved_evidence_and_inventory_reconstruction_not_new_scientific_readback",
        "new_measurement_training_or_final_access": False,
        "original_P6_10_acceptance_complete": False,
        "coverage": resources._COVERAGE,
    },
    _RETENTION: {
        "schema_id": "p610_retention_costs_audit_v1",
        "protocol_id": REQUESTS[_RETENTION]["protocol_id"],
        "status": "completed",
        "validation_scope": "two_current_source_bound_unchanged_complete_original_training_readers_and_full_retention_projection",
        "new_measurement_training_or_final_access": False,
        "original_P6_10_acceptance_complete": False,
        "coverage": retention.DECLARATIONS["coverage"],
        "stage_totals": retention.DECLARATIONS["stage_totals"],
        "complete_training_references_identity": _pin(
            REFERENCE_REPORT_BYTES, REFERENCE_REPORT_SHA256
        ),
    },
    _REPORT: {
        "schema_id": "p611_confirmation_report_audit_v1",
        "protocol_id": REQUESTS[_REPORT]["protocol_id"],
        "status": "completed",
        "validation_scope": "bound_complete_report_and_artifact_readback",
        "new_training_or_final_source_access": False,
        "coverage": report.DECLARATIONS["coverage"],
        "cost_vector_identity": report.DECLARATIONS["cost_vector_identity"],
        "analysis_repetition": {
            "identities": [report.ANALYSIS_ID, report.ANALYSIS_ID],
            "complete_payloads_equal": True,
            "complete_analysis_equal": True,
        },
    },
}


def _process(request: _Row, stem: str) -> None:
    environment = request["environment"]
    command = request["command"]
    if (
        type(environment) is not dict
        or environment.keys() != {"python_version", "numpy_version", "platform", "processor"}
        or any(type(value) is not str for value in environment.values())
        or type(command) is not list
        or len(command) != 6
        or any(type(arg) is not str or not arg for arg in command)
        or command[1:5] != ["-m", "scripts.run_" + stem, "--publish", "--output-dir"]
    ):
        raise ValueError("historical publication command or environment differs")
    folder = PureWindowsPath(command[-1])
    directory = stem.replace("_", "-")
    if (
        ".." in folder.parts
        or folder.parts[-3:-1] != ("artifacts", "runs")
        or folder.name not in (directory, directory + "-repeat")
        or datetime.fromisoformat(request["started_utc"]).utcoffset() != timedelta(0)
    ):
        raise ValueError("historical publication destination or timestamp differs")


def _source_digest(family: str, request: _Row) -> str:
    count, digest = SOURCES[family]
    sources = request["source_sha256"]
    if (
        type(sources) is not dict
        or len(sources) != count
        or any(
            type(path) is not str or not path or not re.fullmatch("[a-f0-9]{64}", pin)
            for path, pin in sources.items()
        )
        or sha256(_canonical(sources).encode()).hexdigest() != digest
    ):
        raise ValueError("historical report source inventory differs")
    return digest


def _fixed(body: _Row, declared: _Row, dynamic: set[str]) -> None:
    # Canonical JSON keeps authority flags and integer counters distinct even in nested maps.
    if type(body) is not dict or body.keys() != declared.keys() | dynamic:
        raise ValueError("historical report schema differs")
    if _canonical({key: body[key] for key in declared}) != _canonical(declared):
        raise ValueError("historical report publication declaration differs")


def verify_seals(family: str, request: _Row, audit: _Row) -> dict[str, str]:
    """Check an admitted pair; the caller binds request/result/Markdown bytes and timing."""
    try:
        digest = _source_digest(family, request)
        saved = {"source_map_sha256": digest, "inputs": INPUTS[family]}
        request_fields = {"command", "environment", "started_utc", "source_sha256"}
        if family == _REPORT:
            request_fields.add("analysis_contract")
            if (
                sha256(_canonical(request["analysis_contract"]).encode()).hexdigest()
                != REQUESTS[family]["analysis_contract_sha256"]
            ):
                raise ValueError("historical report analysis seal differs")
        _fixed(request, {**REQUESTS[family], **saved}, request_fields)
        _fixed(
            audit,
            {**AUDITS[family], **saved},
            {"request_identity", "files", "derivative_validation_elapsed_seconds"},
        )
        _process(request, request["schema_id"].removesuffix("_request_v1"))
        return {
            "source_map_sha256": digest,
            "validation_scope": audit["validation_scope"],
            "protocol_id": request["protocol_id"],
        }
    except (LookupError, TypeError, AttributeError, OverflowError, RecursionError, ValueError):
        raise ValueError("historical report seal mismatch") from None
