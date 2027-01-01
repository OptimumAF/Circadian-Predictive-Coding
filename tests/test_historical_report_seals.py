"""Invented sealed maps for the four original derivative request/audit schemas."""

from copy import deepcopy
from hashlib import sha256
import json
from typing import Any

import pytest

from src.app import historical_report_seals as seals

_Row = dict[str, Any]
_MATRIX = "derived-matrix"
_RESOURCES = "derived-resources"
_RETENTION = "derived-retention-costs"
_REPORT = "derived-confirmation-report"

# The four publication writers declare different scopes even on successful readback.
_CONTRACTS = {
    _MATRIX: (
        "p69-confirmation-matrix",
        "p69_stored_confirmation_stage_task_matrix_v1",
        "bound_complete_stored_matrix_and_artifact_readback",
    ),
    _RESOURCES: (
        "p610-resource-inventory",
        "p610_original_resource_field_scope_inventory_v1",
        "complete_current_saved_evidence_and_inventory_reconstruction_not_new_scientific_readback",
    ),
    _RETENTION: (
        "p610-retention-costs",
        "p610_original_checkpoint_owned_retention_costs_v1",
        "two_current_source_bound_unchanged_complete_original_training_readers_and_full_retention_projection",
    ),
    _REPORT: (
        "p611-confirmation-report",
        "p611_exhaustive_confirmation_report_v1",
        "bound_complete_report_and_artifact_readback",
    ),
}


def _digest(value: _Row) -> str:
    compact = json.dumps(value, separators=(",", ":"), sort_keys=True)
    return sha256(compact.encode("ascii")).hexdigest()


def _records(monkeypatch: pytest.MonkeyPatch, family: str) -> tuple[_Row, _Row]:
    sources = {"src/invented.py": "b" * 64, "src/a.py": "c" * 64}
    digest = _digest(sources)
    inputs = {"invented": {"byte_count": 1, "sha256": "a" * 64}}
    monkeypatch.setitem(seals.SOURCES, family, (len(sources), digest))
    monkeypatch.setitem(seals.INPUTS, family, deepcopy(inputs))
    contract = {"invented": 1}
    if family == _REPORT:
        monkeypatch.setitem(seals.REQUESTS[family], "analysis_contract_sha256", _digest(contract))
    stem = _CONTRACTS[family][0]
    module = "scripts.run_" + stem.replace("-", "_")
    directory = stem + ("-repeat" if family in (_MATRIX, _RESOURCES) else "")
    request: _Row = deepcopy(seals.REQUESTS[family])
    if family == _REPORT:
        request["analysis_contract"] = contract
    request.update(
        inputs=deepcopy(inputs),
        source_sha256=sources,
        source_map_sha256=digest,
        command=[
            "D:/private/python.exe",
            "-m",
            module,
            "--publish",
            "--output-dir",
            f"D:/private/artifacts/runs/{directory}",
        ],
        environment={
            "python_version": "3.11.0",
            "numpy_version": "1.26.4",
            "platform": "invented",
            "processor": "private",
        },
        started_utc="2026-07-11T02:03:14.500000+00:00",
    )
    audit: _Row = deepcopy(seals.AUDITS[family])
    audit.update(
        inputs=deepcopy(inputs),
        source_map_sha256=digest,
        request_identity={"byte_count": 7, "sha256": "d" * 64},
        files={
            "result": {"byte_count": 13, "sha256": "e" * 64},
            "markdown": {"byte_count": 11, "sha256": "f" * 64},
        },
        derivative_validation_elapsed_seconds=1.25,
    )
    return request, audit


@pytest.mark.parametrize("family", _CONTRACTS)
def test_seals_return_only_declared_public_fields(
    monkeypatch: pytest.MonkeyPatch, family: str
) -> None:
    request, audit = _records(monkeypatch, family)
    snapshot = deepcopy((request, audit))
    _, protocol, scope = _CONTRACTS[family]
    assert seals.verify_seals(family, request, audit) == {
        "protocol_id": protocol,
        "validation_scope": scope,
        "source_map_sha256": _digest(request["source_sha256"]),
    }
    assert (request, audit) == snapshot


def test_resealing_both_source_claims_cannot_replace_the_closed_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request, audit = _records(monkeypatch, _REPORT)
    sources = request["source_sha256"]
    sources["src/a.py"] = "9" * 64
    request["source_map_sha256"] = audit["source_map_sha256"] = _digest(sources)
    with pytest.raises(ValueError):
        seals.verify_seals(_REPORT, request, audit)


def test_authority_flags_are_literals_even_when_zero_compares_equal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request, audit = _records(monkeypatch, _RESOURCES)
    request["new_measurement_training_or_final_access_authorized"] = 0
    with pytest.raises(ValueError):
        seals.verify_seals(_RESOURCES, request, audit)


def test_matching_nested_inputs_still_require_an_independent_typed_pin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request, audit = _records(monkeypatch, _RETENTION)
    for body in (request, audit):
        body["inputs"]["invented"]["byte_count"] = True
    with pytest.raises(ValueError):
        seals.verify_seals(_RETENTION, request, audit)


def test_matching_protocol_cannot_be_borrowed_from_another_family(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request, audit = _records(monkeypatch, _MATRIX)
    request["protocol_id"] = audit["protocol_id"] = _CONTRACTS[_REPORT][1]
    with pytest.raises(ValueError):
        seals.verify_seals(_MATRIX, request, audit)


@pytest.mark.parametrize(
    "fault", ["audit_input", "audit_source", "scope_transfer", "producer_module"]
)
def test_refuse_unilateral_substitution(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    request, audit = _records(monkeypatch, _RETENTION)
    if fault == "audit_input":
        audit["inputs"]["invented"]["sha256"] = "3" * 64
    elif fault == "audit_source":
        audit["source_map_sha256"] = "4" * 64
    elif fault == "scope_transfer":
        audit["validation_scope"] = _CONTRACTS[_RESOURCES][2]
    else:
        request["command"][2] = "scripts.run_p69_confirmation_matrix"
    with pytest.raises(ValueError):
        seals.verify_seals(_RETENTION, request, audit)
