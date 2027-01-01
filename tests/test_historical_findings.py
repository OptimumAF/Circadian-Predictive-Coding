"""Historical findings envelope controls. Opaque labels only, no interval work."""

from copy import deepcopy
from hashlib import sha256
import json
from typing import Any

import pytest

from src.app import historical_findings as findings

Row = dict[str, Any]
FIRST = "p612-confirmation-findings-pure/findings.result.json"
REPEAT = "p612-confirmation-findings-repeat-pure/findings.result.json"
PRIVATE = "private_marker_for_inert_observations"


def _pin(raw: bytes) -> tuple[int, str]:
    assert 0 < len(raw) <= 48 * 1024
    return len(raw), sha256(raw).hexdigest()


def _bind(monkeypatch, body: Row) -> dict[str, bytes]:
    raw = json.dumps(body, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    monkeypatch.setattr(findings, "PINS", dict.fromkeys((FIRST, REPEAT), _pin(raw)))
    return {FIRST: raw, REPEAT: raw}


def _link(monkeypatch, body: Row) -> None:
    raw = (
        json.dumps(
            body["original_report"], indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False
        )
        + "\n"
    ).encode()
    length, digest = _pin(raw)
    identity = {"byte_count": length, "sha256": digest}
    monkeypatch.setattr(findings, "REPORT_ID", identity.copy())
    body["report_identity"] = identity


@pytest.fixture
def declaration(monkeypatch) -> Row:
    fixed: Row = deepcopy(findings.DECLARATIONS)
    report = {
        "coverage": deepcopy(fixed["coverage"]["original_report"]),
        "replication": deepcopy(fixed["replication"]),
        "analysis": {
            "contract_sha256": fixed["analysis_contract_sha256"],
            "evaluation_role": fixed["score_role"],
            "cells": [{"roles": PRIVATE}],
        },
        "analysis_contract": {
            "comparison_sign": "left_minus_right",
            "primary_statement_count": 116,
        },
        "provenance": {"source_map": PRIVATE},
        "scored_run_facts": [{"process": PRIVATE}],
    }
    fixed.update(
        original_report=report,
        primary_statements=[
            {"statement_id": f"stub-{index}", "source_pointer": f"/{PRIVATE}/{index}"}
            for index in range(116)
        ],
        hypothesis_conclusions=[
            {
                **deepcopy(row),
                "statement_ids": [f"stub-{index}"],
                "context_classification_counts": {"inert": 1},
            }
            for index, row in enumerate(findings.CONCLUSIONS)
        ],
    )
    _link(monkeypatch, fixed)
    return fixed


@pytest.fixture
def admitted(monkeypatch):
    # The row owner covers all stored statement and endpoint links separately.
    submissions: list[Row] = []
    monkeypatch.setattr(findings, "validate_statements", submissions.append)
    return submissions


def test_filenames_and_embedded_confirmation_report_use_the_published_pins():
    pin = (9_069_422, "89de3237ac7deb6ca443d3e2f9a19038331f322ab3659763e785b4dabdecad95")
    assert findings.PINS == {FIRST: pin, REPEAT: pin}
    assert findings.REPORT_ID == {
        "byte_count": 7_537_678,
        "sha256": "363ed97dba808281d13224526b4b36614ae452188cade256992b530b6ab03088",
    }


def test_public_mapping_preserves_order_and_historical_limits_without_pointer_data(
    monkeypatch, declaration, admitted
):
    inputs = _bind(monkeypatch, declaration)
    public = findings.build_view(inputs)
    assert admitted == [declaration]
    assert set(public) == {"primary_statements", "hypothesis_conclusions"}
    assert public["primary_statements"] == [
        {"statement_id": f"stub-{index}"} for index in range(116)
    ]
    decisions = public["hypothesis_conclusions"]
    assert decisions == declaration["hypothesis_conclusions"]
    assert [row["hypothesis_id"] for row in decisions] == ["H1", "H2", "H3", "H4"]
    assert all(row["status"] == "unresolved" for row in decisions)
    assert all(row["remaining_uncertainty"] for row in decisions)
    surface = json.dumps(public, allow_nan=False)
    for key in (PRIVATE, "source_pointer", "scored_run_facts", "original_report", "provenance"):
        assert key not in surface


def test_validator_refusal_prevents_even_a_partial_decision_projection(monkeypatch, declaration):
    calls: list[Row] = []

    def reject(value):
        calls.append(value)
        raise ValueError("synthetic row refusal")

    monkeypatch.setattr(findings, "validate_statements", reject)
    inputs = _bind(monkeypatch, declaration)
    with pytest.raises(ValueError):
        findings.build_view(inputs)
    assert calls == [declaration]


@pytest.mark.parametrize("fault", ["missing", "size", "digest", "independent_pin"])
def test_pair_digest_and_repeat_equality_must_precede_decoding(
    monkeypatch, declaration, admitted, fault
):
    inputs = _bind(monkeypatch, declaration)
    if fault == "missing":
        del inputs[REPEAT]
    elif fault == "size":
        inputs[REPEAT] = inputs[REPEAT][:-1]
    elif fault == "digest":
        inputs[REPEAT] = b"!" + inputs[REPEAT][1:]
    else:
        inputs[REPEAT] += b" "
        findings.PINS[REPEAT] = _pin(inputs[REPEAT])
    monkeypatch.setattr(findings, "_decode", lambda raw: pytest.fail("premature decode"))
    with pytest.raises(ValueError):
        findings.build_view(inputs)
    assert admitted == []


@pytest.mark.parametrize("raw", [b'{"k":{"a":9,"a":9}}', b'{"k":1e999}'])
def test_duplicate_or_nonfinite_nested_value_is_rejected(raw):
    with pytest.raises(ValueError):
        findings._decode(raw)


@pytest.mark.parametrize(
    "path,value",
    [
        ("fresh_official_reader_authority", 0),
        ("original_p612_acceptance_complete", True),
        ("new_training_scoring_or_final_source_access", True),
        ("coverage.statement_classifications.interval_ineligible", 0),
        ("interpretation_rules.secondary", "secondary_can_replace_primary"),
        ("hypothesis_conclusions.3.status", "confirmed"),
        ("hypothesis_conclusions.0.remaining_uncertainty", "none"),
        ("original_report.analysis.evaluation_role", "new_reader"),
        ("original_report.provenance.source_map", "stale_embedded_identity"),
    ],
)
def test_repinning_cannot_change_declarations_or_admit_an_unlinked_report(
    monkeypatch, declaration, admitted, path, value
):
    current: Any = declaration
    *parents, field = path.split(".")
    for part in parents:
        current = current[int(part)] if isinstance(current, list) else current[part]
    assert field in current
    current[field] = value
    if field == "evaluation_role":
        # Counterfeit the link too. A valid digest cannot grant an altered role.
        _link(monkeypatch, declaration)
    inputs = _bind(monkeypatch, declaration)
    with pytest.raises(ValueError):
        findings.build_view(inputs)
    assert admitted == []
