"""Historic matrix admission on in-memory placeholders and no measurements."""

from copy import deepcopy
from hashlib import sha256
import json
from typing import Any

import pytest

from src.app import historical_matrix as matrix

Row = dict[str, Any]
ORIGINAL = "p69-confirmation-matrix/confirmation-matrix.result.json"
REPEAT = "p69-confirmation-matrix-repeat/confirmation-matrix.result.json"


def test_public_pair_is_the_accepted_declaration():
    identity = (1973394, "a1e968677a7ff98ee0c8b43b3ed3945aef34547d3f7c835edccc9f564d06a086")
    assert matrix.PINS == {ORIGINAL: identity, REPEAT: identity}
    # Public 112-source binding from docs/p69-confirmation-matrix.md.
    assert (
        matrix.SOURCE_MAP_SHA256
        == "4885420a055a3d23f852baddcd32fcc23416c614d33cd30091ac5f543cca7f92"
    )
    # Accepted counts are independent of the row placeholders.
    assert matrix._DECLARATIONS["coverage"] == {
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
    }
    assert matrix._DECLARATIONS["replication"] == {
        "unit": "source_seed_within_declared_family",
        "planned_seeds_per_vector": 10,
        "distinct_source_seeds": 50,
        "deterministic_repeat_adds_replications": False,
        "families_pooled": False,
    }


@pytest.fixture
def received(monkeypatch):
    # Ordered role validation has separate controls. Keep this boundary inert.
    calls: list[Row] = []
    monkeypatch.setattr(matrix, "validate_rows", calls.append)
    return calls


def _source_digest(sources: dict[str, str]) -> str:
    canonical = json.dumps(sources, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode("ascii")).hexdigest()


@pytest.fixture
def declaration(monkeypatch) -> Row:
    # Empty row markers supply cardinality only. Ends distinguish reversal or truncation.
    rows: list[Row] = [{} for _ in range(560)]
    rows[0] = {"synthetic": "first", "unavailable": None}
    rows[-1] = {"synthetic": "last", "labels": ["z", "a"]}
    # Bind the synthetic map before any mutations or whole-body repinning.
    sources = {f"src/synthetic/declared_{i:03}.py": f"{i:064x}" for i in range(112, 0, -1)}
    digest = _source_digest(sources)
    monkeypatch.setattr(matrix, "SOURCE_MAP_SHA256", digest)
    provenance = {
        "validation_scope": "current_source_bound_complete_original_report_readback_and_stored_matrix",
        "source_sha256": sources,
        "source_map_sha256": digest,
        "inputs": {
            "report_files": deepcopy(matrix.REPORT_FILES),
            "original_inputs": {"invented.json": {"byte_count": 2, "sha256": "d" * 64}},
            "scope_identity": deepcopy(matrix.SCOPE_ID),
            "scoring_manifest_sha256": matrix.SCORING_MANIFEST_SHA256,
            "analysis_contract_sha256": matrix._DECLARATIONS["analysis_contract_sha256"],
        },
        "new_training_or_final_source_access": False,
    }
    return {**deepcopy(matrix._DECLARATIONS), "provenance": provenance, "rows": rows}


def _pin(raw: bytes) -> tuple[int, str]:
    assert 0 < len(raw) <= 24 * 1024
    return len(raw), sha256(raw).hexdigest()


def _admit(monkeypatch, declaration: Row) -> dict[str, bytes]:
    raw = json.dumps(declaration, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    monkeypatch.setattr(matrix, "PINS", dict.fromkeys((ORIGINAL, REPEAT), _pin(raw)))
    return {ORIGINAL: raw, REPEAT: raw}


def test_projection_retains_order_and_both_public_identities_once(
    monkeypatch, declaration, received
):
    bodies = _admit(monkeypatch, declaration)
    admitted = bodies.copy()
    decoded = []
    decode = matrix._decode

    def observe(raw):
        decoded.append(raw)
        return decode(raw)

    monkeypatch.setattr(matrix, "_decode", observe)
    view = matrix.build_view(bodies)
    assert decoded == [admitted[ORIGINAL]]
    assert received == [declaration]
    assert view["matrix"] == declaration
    assert view["matrix"]["stage_axis"] == ["after_a", "after_b"]
    assert view["matrix"]["task_axis"] == ["a", "b"]
    assert view["matrix"]["measured_endpoint_order"] == ["a_after_a", "a_after_b", "b_after_b"]
    assert set(view) == {"matrix", "scope", "pins"}
    assert view["pins"] == {
        name: {"bytes": len(body), "sha256": sha256(body).hexdigest()}
        for name, body in admitted.items()
    }
    scope = view["scope"]
    assert scope["schema_id"] == "p69_historical_matrix_view_v1"
    assert scope["historical_only"] is True
    assert scope["new_training_or_final_source_access"] is False
    assert scope["repeat_adds_replications"] is False
    assert scope["forward_transfer_measured"] is False
    assert scope["original_fully_measured_matrix_acceptance_complete"] is False


def test_row_refusal_prevents_the_view(monkeypatch, declaration):
    calls = []

    def reject(body):
        calls.append(body)
        raise ValueError("synthetic row refusal")

    monkeypatch.setattr(matrix, "validate_rows", reject)
    bodies = _admit(monkeypatch, declaration)
    with pytest.raises(ValueError):
        matrix.build_view(bodies)
    assert calls == [declaration]


@pytest.mark.parametrize("fault", ["missing", "renamed", "length", "digest", "rebound_repeat"])
def test_both_pins_and_repeat_equality_precede_first_decode(
    monkeypatch, declaration, received, fault
):
    bodies = _admit(monkeypatch, declaration)
    if fault == "missing":
        del bodies[REPEAT]
    elif fault == "renamed":
        bodies["unexpected"] = bodies.pop(ORIGINAL)
    elif fault == "length":
        bodies[REPEAT] = bodies[REPEAT][:-1]
    elif fault == "digest":
        size, _ = matrix.PINS[REPEAT]
        matrix.PINS[REPEAT] = (size, "f" * 64)
    else:
        bodies[REPEAT] += b" "
        matrix.PINS[REPEAT] = _pin(bodies[REPEAT])
    monkeypatch.setattr(matrix, "_decode", lambda raw: pytest.fail("decode before admission"))
    with pytest.raises(ValueError):
        matrix.build_view(bodies)
    assert received == []


@pytest.mark.parametrize(
    "body", [b'{"k":{"x":false,"x":false}}', b'{"x":NaN}', b'{"x":1e999}', b"[]"]
)
def test_decoder_rejects_unusable_declarations(body):
    with pytest.raises(ValueError):
        matrix._decode(body)


@pytest.mark.parametrize(
    "path,value",
    [
        ("new_training_or_final_source_access", True),
        ("original_fully_measured_matrix_acceptance_complete", 0),
        ("replication.deterministic_repeat_adds_replications", True),
        ("replication.families_pooled", True),
        ("report_identity.byte_count", 1),
        ("report_identity.sha256", "b" * 64),
        ("analysis_contract_sha256", "a" * 64),
        ("coverage.failed_endpoints", False),
        ("coverage.backward_transfer_directions.negative", 0),
        ("measured_endpoint_order", ["a_after_a", "b_after_b", "a_after_b"]),
        ("transfer_scope", "forward_measured"),
        ("rows", []),
    ],
)
def test_rebinding_both_copies_cannot_override_original_contract(
    monkeypatch, declaration, received, path, value
):
    owner = declaration
    *keys, leaf = path.split(".")
    for key in keys:
        owner = owner[key]
    assert leaf in owner
    owner[leaf] = value
    bodies = _admit(monkeypatch, declaration)
    with pytest.raises(ValueError):
        matrix.build_view(bodies)
    assert received == []


@pytest.mark.parametrize(
    "fault", ["omitted", "integer_seal", "stale_map", "rehashed_map", "analysis", "repeat_result"]
)
def test_provenance_must_survive_repinning_before_any_row_admission(
    monkeypatch, declaration, received, fault
):
    provenance = declaration["provenance"]
    inputs = provenance["inputs"]
    if fault == "omitted":
        del declaration["provenance"]
    elif fault == "integer_seal":
        provenance["new_training_or_final_source_access"] = 0
    elif fault in ("stale_map", "rehashed_map"):
        sources = provenance["source_sha256"]
        sources[next(iter(sources))] = "f" * 64
        if fault == "rehashed_map":
            provenance["source_map_sha256"] = _source_digest(sources)
            assert provenance["source_map_sha256"] != matrix.SOURCE_MAP_SHA256
    elif fault == "analysis":
        inputs["analysis_contract_sha256"] = "b" * 64
    else:
        repeat = inputs["report_files"][1]["files"]
        repeat["result"] = {**repeat["result"], "sha256": "a" * 64}
        assert inputs["report_files"][0]["files"]["result"] == declaration["report_identity"]
    bodies = _admit(monkeypatch, declaration)
    with pytest.raises(ValueError):
        matrix.build_view(bodies)
    assert received == []
