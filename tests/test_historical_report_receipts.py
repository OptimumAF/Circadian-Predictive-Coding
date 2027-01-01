"""Invented publication envelopes around an inert family-specific seal verifier."""

from hashlib import sha256
import json
from typing import Any

import pytest

from src.app import historical_report_receipts as receipts

Row = dict[str, Any]
_FAMILIES = {
    "derived-matrix": ("p69", "confirmation-matrix"),
    "derived-resources": ("p610", "resource-inventory"),
    "derived-retention-costs": ("p610", "retention-costs"),
    "derived-confirmation-report": ("p611", "confirmation-report"),
}
_PRIVATE = "PRIVATE_SENTINEL"


def _encode(row: Row) -> bytes:
    return (json.dumps(row, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")


def _identity(raw: bytes) -> Row:
    return {"byte_count": len(raw), "sha256": sha256(raw).hexdigest()}


def _invented(fault=""):
    bodies: dict[str, bytes] = {}
    pins: dict[str, tuple[int, str]] = {}
    expected = []
    for family, (phase, stem) in _FAMILIES.items():
        for suffix, attempt, elapsed in (("", "original", 0.25), ("-repeat", "repeat", 0.5)):
            directory = f"{phase}-{stem}{suffix}"
            root = f"{directory}/{stem}"
            last = family == "derived-confirmation-report" and suffix == "-repeat"
            source = sha256(stem.encode()).hexdigest()
            request: Row = {
                "protocol_id": family + "_protocol",
                "source_map_sha256": source,
                "inputs": {"label": _PRIVATE},
                "environment": {"processor": _PRIVATE},
                "started_utc": f"2000-01-01T00:00:0{int(bool(suffix))}+00:00",
                "command": [
                    _PRIVATE,
                    "-m",
                    f"scripts.run_{phase}_{stem.replace('-', '_')}",
                    "--publish",
                    "--output-dir",
                    f"D:/{_PRIVATE}/{directory}",
                ],
                "validation_budget_seconds": 120 if family == "derived-resources" else 180,
            }
            if last and fault == "request_drift":
                request["environment"] = {"processor": "other"}
            req = _encode(request)
            result = _identity(f"{stem}:json".encode())
            markdown = _identity(f"{stem}:markdown".encode())
            audit: Row = {
                "protocol_id": request["protocol_id"],
                "validation_scope": f"{family}_scope",
                "source_map_sha256": source,
                "inputs": request["inputs"],
                "status": "completed",
                "request_identity": _identity(req),
                "files": {"result": result.copy(), "markdown": markdown.copy()},
                "coverage": {"cells": 1},
                "derivative_validation_elapsed_seconds": elapsed,
            }
            if last:
                if fault == "request_link":
                    audit["request_identity"] = _identity(
                        bodies[f"{phase}-{stem}/{stem}.request.json"]
                    )
                elif fault == "failed":
                    audit["status"] = "failed"
                elif fault == "swapped":
                    audit["files"] = {"result": markdown, "markdown": result}
                elif fault == "coverage":
                    audit["coverage"] = {"cells": True}
                elif fault == "repeat_markdown":
                    markdown = _identity(b"other markdown")
                    audit["files"]["markdown"] = markdown
                elif fault == "wall":
                    audit["derivative_validation_elapsed_seconds"] = 180
                elif fault == "boolean":
                    audit["derivative_validation_elapsed_seconds"] = False
            if family == "derived-resources" and suffix and fault == "short_cap":
                audit["derivative_validation_elapsed_seconds"] = 120
            saved = _encode(audit)
            if last and fault == "noncanonical":
                saved = saved.rstrip(b"\n")
            bodies[root + ".request.json"] = req
            bodies[root + ".audit.json"] = saved
            row = {
                "family": family,
                "attempt": attempt,
                "protocol_id": family + "_protocol",
                "source_map_sha256": source,
                "validation_scope": family + "_scope",
                "derivative_validation_elapsed_seconds": elapsed,
            }
            for role, identity in (
                ("request", _identity(req)),
                ("audit", _identity(saved)),
                ("result", result),
                ("markdown", markdown),
            ):
                extension = "md" if role == "markdown" else role + ".json"
                pins[root + "." + extension] = identity["byte_count"], identity["sha256"]
                row[role + "_bytes"] = identity["byte_count"]
                row[role + "_sha256"] = identity["sha256"]
            expected.append(row)
    assert len(pins) == 32 and len(bodies) == 16
    if fault == "extra_body":
        bodies["p69-confirmation-matrix/confirmation-matrix.result.json"] = b"unwanted"
    return pins, bodies, expected


@pytest.fixture
def verified(monkeypatch):
    calls: list[str] = []

    def seals(family, request, audit):
        calls.append(family)
        assert request["protocol_id"] == audit["protocol_id"] == family + "_protocol"
        return {
            "protocol_id": request["protocol_id"],
            "validation_scope": audit["validation_scope"],
            "source_map_sha256": request["source_map_sha256"],
        }

    monkeypatch.setattr(receipts, "verify_seals", seals)
    return calls


def test_admitted_processes_keep_their_own_times_and_opaque_file_pins(verified):
    pins, bodies, expected = _invented()
    rows = receipts.build_rows(pins, bodies)
    assert rows == expected
    assert verified == [row["family"] for row in expected]
    assert _PRIVATE not in json.dumps(rows)


@pytest.mark.parametrize(
    "fault",
    [
        "request_link",
        "request_drift",
        "failed",
        "swapped",
        "coverage",
        "repeat_markdown",
        "wall",
        "boolean",
        "short_cap",
        "noncanonical",
        "extra_body",
    ],
)
def test_bad_pair_or_link_refuses_the_whole_inventory(verified, fault):
    pins, bodies, _ = _invented(fault)
    with pytest.raises(ValueError) as refusal:
        receipts.build_rows(pins, bodies)
    assert _PRIVATE not in str(refusal.value)
