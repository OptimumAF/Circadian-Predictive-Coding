"""Invented declarations for four workers. Results have opaque identities only."""

from copy import deepcopy
from hashlib import sha256
import json
from typing import Any
from unittest.mock import Mock

import pytest

from src.app import historical_p67_receipts as receipts

Row = dict[str, Any]
Plan = dict[str, tuple[int, str]]
PRIVATE = "invented_private_value"
ATTEMPTS = (
    ("train", "original"),
    ("train", "repeat"),
    ("scored", "original"),
    ("scored", "repeat"),
)
TOTALS = {
    "cells": 1,
    "wake_updates": 24,
    "applied_replay_updates": 1,
    "rejected_executed_replay_updates": 1,
    "executed_optimizer_updates": 26,
    "guarded_attempts": 1,
    "guard_evaluations": 2,
    "guard_examples": 48,
    "retained_array_bytes_before_copies": 192,
}
OBSERVED = {
    "attempted_updates": 26,
    "executed_updates": 26,
    "by_model_kind": {"backprop": 6, "pc": 8, "circadian": 12},
}
FINAL = {
    "source_provenance_verified": False,
    "release_attempts": 2,
    "release_successes": 2,
    "input_attempts": 2,
    "input_reads": 2,
    "target_attempts": 2,
    "target_reads": 2,
    "prediction_attempts": 3,
    "prediction_returns": 3,
    "prediction_numerical_errors": 0,
    "prediction_examples": 120,
    "unexpected_prediction_errors": 0,
    "blocked_calls": 0,
}


def _path(stage: str, attempt: str, part: str) -> str:
    stem = f"confirmation-{stage}"
    suffix = "" if attempt == "original" else "-repeat"
    return f"artifacts/runs/p67-{stem}{suffix}/{stem}.{part}.json"


def _pin(row: Row) -> tuple[int, str]:
    encoded = (json.dumps(row, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    return len(encoded), sha256(encoded).hexdigest()


def _digest(row: Row) -> str:
    return sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _pair(stage: str, index: int) -> tuple[Row, Row]:
    train = stage == "train"
    manifest: Row = {
        **receipts._LIMITS,
        "protocol_id": "continual_mechanism_confirmation_scope_v1",
        "role_counts": [72, 24, 24, 36, 12, 12],
        "score_role": "independent_confirmation_final_test",
        "global_train_gate_required": True,
        "uncertainty_contract_required_before_scoring": True,
    }
    if not train:
        manifest = {
            "train_manifest": manifest,
            "protocol_id": receipts._PROTOCOLS[stage],
            "analysis_contract_sha256": "c" * 64,
        }
    sources = {f"src/{PRIVATE}.py": "a" * 64}
    shared: Row = {
        "protocol_id": receipts._PROTOCOLS[stage],
        "manifest_sha256": _digest(manifest),
        "source_sha256": sources,
    }
    if train:
        shared.update(scope_record_sha256=receipts._SCOPE, adapter_sha256="b" * 64)
    else:
        shared.update(
            source_map_sha256=_digest(sources),
            analysis_contract_sha256="c" * 64,
            reference_report_sha256=_pin({"marker": PRIVATE})[1],
        )
    request: Row = {
        **deepcopy(shared),
        "schema_id": f"p67_confirmation_{stage}_request_v1",
        "manifest": manifest,
        "summary": deepcopy(receipts._TRAIN_SUMMARY if train else receipts._SCORED_SUMMARY),
        "limits": dict(receipts._LIMITS),
        "command": [PRIVATE, f"attempt-{index}"],
        "environment": {
            "python_version": "3.11.0",
            "numpy_version": "2.1.0",
            "platform": PRIVATE,
            "processor": PRIVATE,
        },
        "started_utc": f"2026-01-01T00:00:0{index}+00:00",
        "outer_selection_scored": False,
    }
    work = {
        "by_seed": [{**TOTALS, "family": "sleep", "seed": 101, "maximum_transient_width": 14}],
        "totals": TOTALS.copy(),
        "maximum_transient_width": 14,
    }
    audit: Row = {
        **shared,
        "schema_id": f"p67_confirmation_{stage}_audit_v1",
        "status": "completed",
        "work": work,
        "observed_updates": deepcopy(OBSERVED),
        "process_rss": {
            "pid": 123400 + index,
            "start_bytes": 128,
            "peak_bytes": 256 + index,
            "sample_count": 3,
            "interval_seconds": 0.005,
        },
        "worker_elapsed_seconds": 1.5,
        "elapsed_seconds": 2.0 + index,
    }
    if train:
        request["final_released"] = False
    else:
        request.update(
            complete_independent_final_required=True, reference_report={"marker": PRIVATE}
        )
        audit.update(
            outer_selection_scored=False,
            validation_scope="bound_child_execution_and_complete_artifact_links",
            final_observation=FINAL.copy(),
        )
    return request, audit


@pytest.fixture
def records(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Row], Plan, Mock]:
    monkeypatch.setattr(receipts, "_SEEDS", (("sleep", 101),))
    monkeypatch.setattr(receipts, "_TOTALS", deepcopy(TOTALS))
    monkeypatch.setattr(receipts, "_OBSERVED_UPDATES", deepcopy(OBSERVED))
    monkeypatch.setattr(receipts, "_SOURCE_COUNTS", {"train": 1, "scored": 1})
    observations = [
        (f"{index + 2}.0000000", "1.5000000", 128, 256 + index, 3) for index in range(4)
    ]
    monkeypatch.setattr(receipts, "_OBSERVATIONS", observations)
    # The detailed scored-role and training-bundle proofs have their own controls.
    links = Mock(return_value={"original": FINAL.copy(), "repeat": FINAL.copy()})
    monkeypatch.setattr(receipts, "scoring_links", links)
    bodies: dict[str, Row] = {}
    plan: Plan = {}
    for index, (stage, attempt) in enumerate(ATTEMPTS):
        request, audit = _pair(stage, index)
        req = _path(stage, attempt, "request")
        result = _path(stage, attempt, "result")
        log = _path(stage, attempt, "audit")
        bodies[req] = request
        bodies[log] = audit
        plan[req] = _pin(request)
        plan[result] = (777, "d" * 64 if stage == "train" else "e" * 64)
        audit.update(request_sha256=plan[req][1], result_sha256=plan[result][1])
        plan[log] = _pin(audit)
    return bodies, plan, links


def test_preserves_four_process_receipts_with_public_work_only(records) -> None:
    bodies, plan, links = records
    view = receipts.build_view(bodies, plan)
    links.assert_called_once_with(bodies, plan)
    assert view["schema_id"] == "p67-receipts-v1"
    assert PRIVATE not in json.dumps(view, allow_nan=False)
    assert [(row["stage"], row["attempt"]) for row in view["rows"]] == list(ATTEMPTS)
    for row, (stage, attempt) in zip(view["rows"], ATTEMPTS, strict=True):
        audit = bodies[_path(stage, attempt, "audit")]
        for part in ("request", "result", "audit"):
            assert row[f"{part}_sha256"] == plan[_path(stage, attempt, part)][1]
        assert row["source_map_sha256"] == _digest(audit["source_sha256"])
        assert row["work"] == {**TOTALS, "maximum_transient_width": 14}
        assert row["observed_updates"] == OBSERVED
        assert row["outer_selection_scored"] is False
        assert row["final_released"] is (stage == "scored")
        assert row["final_observation"] == (FINAL if stage == "scored" else None)
        assert row["worker_elapsed_seconds"] == audit["worker_elapsed_seconds"]
        assert row["elapsed_seconds"] == audit["elapsed_seconds"]
        assert row["process_rss"] == {k: v for k, v in audit["process_rss"].items() if k != "pid"}


@pytest.mark.parametrize(
    "fault",
    [
        "request_link",
        "result_link",
        "source",
        "role",
        "released",
        "guard_type",
        "seed_work",
        "observed",
        "worker_limit",
        "rss_peak",
        "score_links",
    ],
)
def test_refuse_even_after_repinning_invented_declarations(records, fault: str) -> None:
    bodies, plan, links = records
    stage = "scored" if fault in ("result_link", "role", "observed", "rss_peak") else "train"
    # Exercise individual work validation before the repeat comparison can reject it.
    attempt = "original" if fault in ("guard_type", "seed_work") else "repeat"
    req = _path(stage, attempt, "request")
    log = _path(stage, attempt, "audit")
    request, audit = bodies[req], bodies[log]
    if fault == "request_link":
        audit["request_sha256"] = plan[_path(stage, "original", "request")][1]
    elif fault == "result_link":
        audit["result_sha256"] = plan[_path("train", "repeat", "result")][1]
    elif fault == "source":
        audit["source_sha256"][f"src/{PRIVATE}.py"] = "f" * 64
    elif fault == "role":
        request["outer_selection_scored"] = 0
    elif fault == "released":
        request["final_released"] = True
    elif fault == "guard_type":
        audit["work"]["by_seed"][0]["guarded_attempts"] = True
    elif fault == "seed_work":
        audit["work"]["by_seed"][0]["rejected_executed_replay_updates"] = 0
    elif fault == "observed":
        audit["observed_updates"]["executed_updates"] = 25
    elif fault == "worker_limit":
        audit["worker_elapsed_seconds"] = float(receipts._LIMITS["wall_limit_seconds"])
    elif fault == "rss_peak":
        audit["process_rss"]["peak_bytes"] = 257
    elif fault == "score_links":
        links.side_effect = ValueError("invented scoring link refusal")
    plan[req] = _pin(request)
    if fault != "request_link":
        audit["request_sha256"] = plan[req][1]
    plan[log] = _pin(audit)
    with pytest.raises(ValueError):
        receipts.build_view(bodies, plan)
