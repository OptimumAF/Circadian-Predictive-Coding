"""Authorization, body linkage and projection checks on invented declarations only."""

from copy import deepcopy
from hashlib import sha256
import json
from typing import Any

import pytest

from src.app import historical_intervals as intervals

Row = dict[str, Any]
ORIGINAL = "p611-confirmation-report/confirmation-report.result.json"
REPEAT = "p611-confirmation-report-repeat/confirmation-report.result.json"
SEALED = "private_marker_fixture"


def _compact(value: object) -> str:
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _pretty(value: object) -> bytes:
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    assert 0 < len(raw) <= 48 * 1024
    return raw


def _pin(raw: bytes) -> tuple[int, str]:
    return len(raw), sha256(raw).hexdigest()


def _bind(monkeypatch, report: Row) -> dict[str, bytes]:
    fixture = _pretty(report)
    monkeypatch.setattr(intervals, "PINS", dict.fromkeys((ORIGINAL, REPEAT), _pin(fixture)))
    return {ORIGINAL: fixture, REPEAT: fixture}


@pytest.fixture
def observed(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(intervals, "validate_vectors", lambda report: calls.append("vectors"))
    monkeypatch.setattr(intervals, "_validate_links", lambda report: calls.append("links"))
    return calls


def test_public_filenames_and_accepted_result_identities():
    identity = (7_537_678, "363ed97dba808281d13224526b4b36614ae452188cade256992b530b6ab03088")
    assert intervals.PINS == {ORIGINAL: identity, REPEAT: identity}


@pytest.mark.parametrize("fault", ["missing", "size", "digest", "repinned_repeat"])
def test_admission_precedes_any_decoding(monkeypatch, report, observed, fault):
    bodies = _bind(monkeypatch, report)
    if fault == "missing":
        del bodies[REPEAT]
    elif fault == "size":
        bodies[REPEAT] = bodies[REPEAT][:-1]
    elif fault == "digest":
        bodies[REPEAT] = b"!" + bodies[REPEAT][1:]
    else:
        bodies[REPEAT] += b" "
        intervals.PINS[REPEAT] = _pin(bodies[REPEAT])
    monkeypatch.setattr(intervals, "_decode", lambda raw: pytest.fail("partial admission"))
    with pytest.raises(ValueError):
        intervals.build_view(bodies)
    assert observed == []


@pytest.mark.parametrize("body", [b'{"s":{"x":0,"x":0}}', b'{"s":1e9999}'])
def test_strict_decoder_refuses_duplicate_or_nonfinite_declarations(body):
    with pytest.raises(ValueError):
        intervals._decode(body)


@pytest.mark.parametrize("seam", ["validate_vectors", "_validate_links"])
def test_report_is_withheld_if_either_independent_boundary_refuses(
    monkeypatch, report, observed, seam
):
    stopped: list[Row] = []

    def refuse(value):
        stopped.append(value)
        raise ValueError("inert refusal")

    monkeypatch.setattr(intervals, seam, refuse)
    bodies = _bind(monkeypatch, report)
    with pytest.raises(ValueError):
        intervals.build_view(bodies)
    assert stopped == [report]


def _analysis_pin(value: Row) -> Row:
    length, digest = _pin(_pretty(value))
    return {"byte_count": length, "sha256": digest}


@pytest.fixture
def report(monkeypatch) -> Row:
    # Only the admission layer runs here. Both full-grid adapters are inert.
    contract = {
        "families": [{"name": "inert"}],
        "comparison_sign": "left_minus_right",
        "score_role": "independent_confirmation_final_test",
        "train_result_sha256": intervals.ANALYSIS_FIELDS["cost_facts_reference_sha256"],
        "primary_statement_count": 116,
        "sample_count": 10,
    }
    digest = _compact(contract)
    monkeypatch.setattr(intervals, "CONTRACT_SHA256", digest)
    analysis: Row = {
        **deepcopy(intervals.ANALYSIS_FIELDS),
        "contract_sha256": digest,
        "cells": [{"private_cell": SEALED}],
        "families": [{"name": "inert", "arms": [{"opaque": None}], "contrasts": []}],
    }
    analysis_id = _analysis_pin(analysis)
    monkeypatch.setattr(intervals, "ANALYSIS_ID", analysis_id)
    sources = {SEALED: "b" * 64}
    monkeypatch.setattr(intervals, "SOURCE_COUNT", 1)
    return {
        **deepcopy(intervals.DECLARATIONS),
        "analysis_contract": contract,
        "analysis": analysis,
        "analysis_repetition": {
            "identities": [analysis_id.copy(), analysis_id.copy()],
            "complete_payloads_equal": True,
            "complete_analysis_equal": True,
        },
        "joined_cells": [{"private_cost": SEALED}],
        "endpoint_evaluations": [{"sealed_label": SEALED, "reserved": None}],
        "final_role_facts": [{"private_role": SEALED}],
        "scored_run_facts": [{"private_worker": SEALED}],
        "provenance": {
            **deepcopy(intervals.PROVENANCE_FIELDS),
            "analysis_contract_sha256": digest,
            "source_sha256": sources,
            "source_map_sha256": _compact(sources),
            "inputs": {},
            "original_training_references": [],
        },
        "cost_reference": {"private_reference": SEALED},
    }


def test_intact_summaries_and_independent_compact_and_pretty_links(monkeypatch, report, observed):
    bodies = _bind(monkeypatch, report)
    view = intervals.build_view(bodies)
    assert sorted(observed) == ["links", "vectors"]
    assert set(view) == {
        "families",
        "analysis_contract",
        "coverage",
        "replication",
        "pins",
        "scope",
    }
    for field in ("analysis_contract", "coverage", "replication"):
        assert view[field] == report[field]
    assert view["pins"] == {
        name: {"bytes": len(raw), "sha256": sha256(raw).hexdigest()} for name, raw in bodies.items()
    }
    families = report["analysis"]["families"]
    assert view["families"] == families
    scope = view["scope"]
    assert scope["families_sha256"] == _compact(families)
    assert scope["endpoints_sha256"] == _compact(report["endpoint_evaluations"])
    assert scope["analysis_identity"] == _analysis_pin(report["analysis"])
    assert scope["analysis_contract_sha256"] == _compact(report["analysis_contract"])
    assert scope["cost_vector_identity"] == report["cost_vector_identity"]
    assert scope["historical_only"] is True
    assert scope["new_training_or_final_source_access"] is False
    assert scope["outer_selection_scored"] is False
    assert view["replication"]["deterministic_repeat_adds_replications"] is False
    assert view["replication"]["families_pooled"] is False
    assert view["replication"]["planned_seeds_per_vector"] == 10
    assert view["replication"]["distinct_source_seeds"] == 50
    assert view["coverage"]["metric_vectors"] == 626
    assert view["coverage"]["primary_contrast_statements"] == 116
    assert view["coverage"]["available_simultaneous_primary_intervals"] == 105
    assert view["coverage"]["null_seed_observations"] == 2
    assert view["coverage"]["negative_seed_observations"] == 935
    public = json.dumps(view, allow_nan=False)
    for private in (
        SEALED,
        "final_role_facts",
        "endpoint_evaluations",
        "joined_cells",
        "cost_reference",
        "scored_run_facts",
        "provenance",
        "pid",
    ):
        assert private not in public


@pytest.mark.parametrize(
    "path,value",
    [
        ("outer_selection_scored", True),
        ("analysis.cells.0.private_cell", "changed_after_pin"),
        ("replication.deterministic_repeat_adds_replications", 0),
        ("provenance.new_training_or_final_source_access", True),
        ("coverage.available_simultaneous_primary_intervals", 116),
        ("coverage.seed_observations", 6260.0),
        ("cost_vector_identity.sha256", "0" * 64),
        ("analysis_repetition.complete_payloads_equal", 1),
        ("analysis_repetition.complete_analysis_equal", False),
        ("analysis_repetition.identities.1.byte_count", 0),
        ("analysis_contract.comparison_sign", "right_minus_left"),
        ("provenance.analysis_contract_sha256", "d" * 64),
        ("provenance.source_map_sha256", "e" * 64),
        ("analysis.evaluation_role", "independent_reanalysis"),
    ],
)
def test_repinning_both_results_cannot_authorize_changed_declarations(
    monkeypatch, report, observed, path, value
):
    target: Any = report
    *parts, field = path.split(".")
    for item in parts:
        target = target[int(item)] if type(target) is list else target[item]
    assert field in target
    target[field] = value
    if path == "analysis.evaluation_role":
        # Keep the synthetic pair linked so this exercises role checks independently.
        pin = _analysis_pin(report["analysis"])
        monkeypatch.setattr(intervals, "ANALYSIS_ID", pin)
        report["analysis_repetition"]["identities"] = [pin.copy(), pin.copy()]
    bodies = _bind(monkeypatch, report)
    with pytest.raises(ValueError):
        intervals.build_view(bodies)
