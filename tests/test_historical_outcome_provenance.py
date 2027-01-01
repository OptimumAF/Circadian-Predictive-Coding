"""Exercise restoration of two invented pure publications from their v2 companions."""

from hashlib import sha256
import json
from typing import Any

import pytest

from src.app import historical_outcome_provenance as binder

Row = dict[str, Any]
_PRIVATE = 'PRIVATE "provenance": {\\n}'
_PURE = "p610-outcome-cost-pure"
_V2 = "p610-outcome-costs-v2"


def _encode(value: Row) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")


def _identity(raw: bytes) -> Row:
    return {"byte_count": len(raw), "sha256": sha256(raw).hexdigest()}


def _markdown(metadata: Row) -> bytes:
    return (
        "# Invented – outcome costs\n\n## Coverage, original contracts and provenance\n\n```json\n".encode()
        + _encode(metadata)
        + b"```\n\n## Original whole process segments\n\n```json\n[]\n```\n"
    )


def _inputs(pure: Row) -> Row:
    files = {name: _identity(name.encode()) for name in ("request", "result", "audit", "markdown")}
    result: Row = {
        "pure_files": [
            {"directory": "artifacts/runs/" + _PURE + suffix, "files": pure}
            for suffix in ("", "-repeat")
        ],
        "prior_handoffs": {},
        "scope_identity": _identity(b"scope"),
        "whole_input_identities": {},
        "current_upstream_requests": {},
    }
    for label, stem in (
        ("report", "p611-confirmation-report"),
        ("retention", "p610-retention-costs"),
        ("inventory", "p610-resource-inventory"),
    ):
        result[label + "_files"] = [
            {"directory": "artifacts/runs/" + stem + suffix, "files": files}
            for suffix in ("", "-repeat")
        ]
        result["whole_input_identities"][label] = files["result"]
        for suffix in ("", "-repeat"):
            result["current_upstream_requests"][label + suffix] = {"inputs": {"key": _PRIVATE}}
    result["current_upstream_requests"]["report"]["scope_identity"] = result["scope_identity"]
    return result


def _fixture(monkeypatch, fault=""):
    coverage = {"cells": 560}
    stages = {"initial": 1}
    metadata = {
        "input_identities": _inputs({})["whole_input_identities"],
        "new_measurement_training_or_final_access": False,
        "original_P6_10_acceptance_complete": False,
        "coverage": coverage,
        "presentation_scope": {"provenance": {"hidden": _PRIVATE}},
        "stage_storage_totals": stages,
        "schema_id": "invented",
    }
    pure_json = {**metadata, "rows": [{"marker": _PRIVATE}]}
    pure = {"result": _identity(_encode(pure_json)), "markdown": _identity(_markdown(metadata))}
    inputs = _inputs(pure)
    report = inputs["report_files"][0]["files"]
    parts = {k: report[k] for k in ("request", "result", "audit")}
    sources = {f"src/invented_{i:03d}.py": "1" * 64 for i in range(127)}
    source_digest = sha256(json.dumps(sources, separators=(",", ":")).encode()).hexdigest()
    scope = (
        "current_source_bound_unchanged_complete_official_report_reader_and_"
        "all_original_outcomes_against_scoped_costs"
    )
    shared = {
        "source_map_sha256": source_digest,
        "inputs": inputs,
        "complete_original_report_parts": parts,
        "complete_original_report_readers": 1,
        "new_measurement_training_or_final_access": False,
    }
    added: Row = {**shared, "source_sha256": sources, "validation_scope": scope}
    if fault == "authority":
        added["new_measurement_training_or_final_access"] = 0
    if fault == "source":
        added["source_sha256"] = {**sources, "src/invented_000.py": "2" * 64}
    result = _encode({**pure_json, "provenance": added})
    md = _markdown({**metadata, "provenance": added})
    delta = len(result) - pure["result"]["byte_count"]
    assert delta == len(md) - pure["markdown"]["byte_count"]
    if fault == "format_drift":
        md = md.replace(source_digest.encode(), b"a" * 64, 1)
    elif fault == "json_tail":
        result = result.replace(b'"marker"', b'"broken"', 1)
    elif fault == "markdown_intro":
        md = md.replace("–".encode(), b"aaa", 1)
    files = {"result": _identity(result), "markdown": _identity(md)}
    pins: dict[str, tuple[int, str]] = {}
    bodies: dict[str, bytes] = {}

    def pin(path, identity):
        pins[path] = identity["byte_count"], identity["sha256"]

    for suffix in ("", "-repeat"):
        pin(f"{_PURE}{suffix}/outcome-costs.result.json", pure["result"])
        pin(f"{_PURE}{suffix}/outcome-costs.md", pure["markdown"])
    for suffix in ("", "-repeat"):
        directory = _V2 + suffix
        root = f"{directory}/outcome-costs"
        request: Row = {
            "schema_id": "p610_outcome_costs_request_v1",
            "protocol_id": "p610_complete_original_outcome_cost_publication_v1",
            "source_sha256": sources,
            "source_map_sha256": source_digest,
            "inputs": inputs,
            "command": [
                "python",
                "-m",
                "scripts.run_p610_outcome_costs",
                "--publish",
                "--output-dir",
                f"D:/invented/{directory}",
            ],
            "started_utc": f"2000-01-01T00:00:0{int(bool(suffix))}+00:00",
            "scope": {
                "cells": 560,
                "contexts": 60,
                "checkpoints": 1680,
                "cell_metrics": 3360,
                "metric_vectors": 626,
                "primary_statements": 116,
                "complete_report_readers": 1,
            },
            "environment": {
                "processor": _PRIVATE,
                "platform": "invented",
                "python_version": "3.11.0",
                "numpy_version": "2.1.0",
            },
            "validation_budget_seconds": 240,
            "new_measurement_training_or_final_access_authorized": False,
            "original_P6_10_acceptance_complete": False,
        }
        if suffix and fault == "request":
            request["command"][0] = "other"
        req = _encode(request)
        audit: Row = {
            **shared,
            "schema_id": "p610_outcome_costs_audit_v1",
            "status": "completed",
            "protocol_id": request["protocol_id"],
            "request_identity": _identity(req),
            "files": files,
            "coverage": coverage,
            "stage_storage_totals": stages,
            "derivative_validation_elapsed_seconds": 0.75 if suffix else 0.25,
            "validation_scope": "one_" + scope.replace("complete", "whole"),
            "original_P6_10_acceptance_complete": False,
        }
        if suffix:
            if fault == "audit":
                audit["request_identity"] = _identity(b"another request")
            elif fault == "elapsed":
                audit["derivative_validation_elapsed_seconds"] = 240
            elif fault == "readers":
                audit["complete_original_report_readers"] = True
            elif fault == "file":
                audit["files"] = {"result": files["markdown"], "markdown": files["result"]}
        if fault == "stages":
            audit["stage_storage_totals"] = {"initial": 2}
        for name, data in (
            ("request.json", req),
            ("audit.json", _encode(audit)),
            ("result.json", result),
            ("md", md),
        ):
            path = f"{root}.{name}"
            pin(path, _identity(data))
            if not suffix or name in ("request.json", "audit.json"):
                bodies[path] = data

    calls: list[str] = []

    def locate(original, published):
        calls.append("locate")
        assert original == _markdown(metadata) and published == md
        return [{"index": 0}]

    upstream = {
        name: (pin["byte_count"], pin["sha256"])
        for name, pin in inputs["whole_input_identities"].items()
    }
    monkeypatch.setattr(binder, "_INPUTS", upstream)
    monkeypatch.setattr(binder, "_SOURCE", source_digest)
    monkeypatch.setattr(binder, "locate", locate)
    monkeypatch.setattr(binder, "DELTA", delta)
    assert len(pins) == 12 and len(bodies) == 6
    return pins, bodies, calls


def test_restore_only_the_outer_provenance_and_keep_nested_lookalikes(monkeypatch):
    pins, bodies, calls = _fixture(monkeypatch)
    rows = binder.build_rows(pins, bodies)
    assert rows == [{"index": 0}]
    assert calls == ["locate"]


@pytest.mark.parametrize(
    "fault",
    [
        "authority",
        "source",
        "format_drift",
        "json_tail",
        "markdown_intro",
        "request",
        "audit",
        "elapsed",
        "readers",
        "file",
        "stages",
    ],
)
def test_rebound_publication_drift_cannot_reach_locator(monkeypatch, fault):
    pins, bodies, calls = _fixture(monkeypatch, fault)
    with pytest.raises(ValueError) as refusal:
        binder.build_rows(pins, bodies)
    assert "locate" not in calls
    assert "PRIVATE" not in str(refusal.value)
