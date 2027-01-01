"""Invented reference envelopes. Never read a publication or trigger a final release."""

from copy import deepcopy
from hashlib import sha256
import json
from typing import Any

import pytest

from src.app import historical_p67_scoring_links as links

Row = dict[str, Any]
TRAIN = "artifacts/runs/p67-confirmation-train"
SCORE = "artifacts/runs/p67-confirmation-scored"
PRIVATE = "PRIVATE_SENTINEL"
COUNTS = {
    "release_attempts": 2,
    "release_successes": 2,
    "input_attempts": 2,
    "input_reads": 2,
    "target_attempts": 2,
    "target_reads": 2,
    "prediction_attempts": 3,
    "prediction_returns": 3,
    "prediction_numerical_errors": 0,
    "prediction_examples": 3,
    "unexpected_prediction_errors": 0,
    "blocked_calls": 0,
    "source_provenance_verified": False,
}


def _digest(row: Row) -> str:
    return sha256(json.dumps(row, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _path(base: str, suffix: str, role: str) -> str:
    return f"{base}{suffix}/{base.split('p67-')[1]}.{role}.json"


def _invented(monkeypatch):
    plan = {}
    for base in (TRAIN, SCORE):
        for suffix in ("", "-repeat"):
            for role in ("request", "audit", "result"):
                path = _path(base, suffix, role)
                label = base if role == "result" else path
                plan[path] = (len(label), sha256(label.encode()).hexdigest())

    family = {"name": "gating", "seeds": [1], "arms": ["backprop_off"], "contrasts": []}
    train = {
        "families": [{**family, "expected_final_counts": [1, 1]}],
        "score_role": "independent_confirmation_final_test",
        "global_train_gate_required": True,
        "uncertainty_contract_required_before_scoring": True,
    }
    source = {PRIVATE: "d" * 64}
    analysis = {
        "families": [{**family, "final_counts": [1, 1]}],
        "score_role": train["score_role"],
        "train_manifest_sha256": _digest(train),
        "train_result_sha256": plan[_path(TRAIN, "", "result")][1],
    }
    bindings = {
        "scope_record_sha256": "a" * 64,
        "adapter_sha256": "b" * 64,
        "manifest_sha256": _digest(train),
        "source_sha256": source,
    }
    bodies: dict[str, Row] = {}
    bundles: list[Row] = []
    for name, suffix in (("canonical", ""), ("repeat", "-repeat")):
        files: dict[str, Row] = {}
        for role in ("request", "audit", "result"):
            size, digest = plan[_path(TRAIN, suffix, role)]
            files[role] = {"byte_count": size, "sha256": digest}
        ref = {
            "name": name,
            "directory": TRAIN + suffix,
            "result_bytes": files["result"]["byte_count"],
            **{f"{role}_sha256": pin["sha256"] for role, pin in files.items()},
        }
        cost = {
            "work": {"invented": 2},
            "observed_updates": {"invented": 2},
            "process_rss": {"pid": PRIVATE},
            "worker_elapsed_seconds": 0.25,
            "elapsed_seconds": 0.5 if suffix else 0.75,
        }
        bodies[_path(TRAIN, suffix, "request")] = {**bindings, "manifest": train}
        bodies[_path(TRAIN, suffix, "audit")] = {
            **bindings,
            **cost,
            "request_sha256": ref["request_sha256"],
            "result_sha256": ref["result_sha256"],
        }
        bundles.append({"reference": ref, "files": files, "complete_readback": True, **cost})

    manifest = {
        "train_manifest": train,
        "analysis_contract": analysis,
        "training_bundles": [bundle["reference"] for bundle in bundles],
        "protocol_id": "continual_mechanism_confirmation_final_scoring_v1",
        "scope_record_sha256": bindings["scope_record_sha256"],
        "training_source_map_sha256": _digest(source),
        "training_adapter_sha256": bindings["adapter_sha256"],
        "analysis_contract_sha256": _digest(analysis),
        "evaluation_endpoints": ["a_after_a", "a_after_b", "b_after_b"],
        "global_facts_match_required": True,
        "global_live_state_before_final_required": True,
        "global_live_state_after_final_required": True,
        "outer_selection_scored": False,
    }
    report = {
        "schema_id": "p67_confirmation_scoring_train_references_v1",
        "scoring_manifest_sha256": _digest(manifest),
        "analysis_contract": analysis,
        "analysis_contract_sha256": _digest(analysis),
        "training_cost_facts_reference_sha256": analysis["train_result_sha256"],
        "bundles": bundles,
        "validation_scope": "complete_train_bundle_readback_and_bound_reference_bytes_only",
        "final_release_authorized": False,
        "confirmation_source_constructed": False,
        "outer_selection_scored": False,
        "final_released": False,
    }
    raw = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    digest = sha256(raw).hexdigest()
    monkeypatch.setattr(links, "REFERENCE_REPORT_BYTES", len(raw))
    monkeypatch.setattr(links, "REFERENCE_REPORT_SHA256", digest)
    monkeypatch.setattr(links, "ANALYSIS_CONTRACT_SHA256", _digest(analysis))
    monkeypatch.setattr(links, "COUNTS", {k: v for k, v in COUNTS.items() if type(v) is int})
    monkeypatch.setattr(links, "KINDS", {"backprop": 3, "pc": 0, "circadian": 0})
    for suffix in ("", "-repeat"):
        common = {
            "analysis_contract_sha256": _digest(analysis),
            "reference_report_sha256": digest,
            "manifest_sha256": _digest(manifest),
            "outer_selection_scored": False,
        }
        bodies[_path(SCORE, suffix, "request")] = deepcopy(
            {
                **common,
                "manifest": manifest,
                "reference_report": report,
                "complete_independent_final_required": True,
            }
        )
        bodies[_path(SCORE, suffix, "audit")] = {
            **common,
            "observed_updates": bundles[0]["observed_updates"],
            "work": bundles[0]["work"],
            "final_observation": _observation(),
        }
    return bodies, plan


def _observation():
    phases = [
        {"family": "gating", "seed": 1, "phase": phase, "example_count": 1} for phase in ("a", "b")
    ]
    releases = [
        {**phase, "role_sha256": tag * 64, "sample_ids": [PRIVATE + tag]}
        for phase, tag in zip(phases, ("a", "b"), strict=True)
    ]
    sources = [
        {**phase, "field": field} for phase in phases for field in ("test_input", "test_target")
    ]
    predictions = [
        {
            **phases[index],
            "arm": "backprop_off",
            "endpoint": endpoint,
            "checkpoint": endpoint[-1],
            "role_sha256": releases[index]["role_sha256"],
            "returned": True,
            "model_kind": "backprop",
            "result": {"correct_count": 0, "failure": None},
        }
        for index, endpoint in ((0, "a_after_a"), (0, "a_after_b"), (1, "b_after_b"))
    ]
    return {
        **COUNTS,
        "schema_id": "p67_confirmation_final_observation_v1",
        "validation_scope": "actual_final_calls_for_supplied_held_inventory_only",
        "by_model_kind": {"backprop": 3, "pc": 0, "circadian": 0},
        "release_events": releases,
        "source_events": sources,
        "prediction_events": predictions,
    }


def test_both_observations_retain_only_counters_and_provenance_limit(monkeypatch):
    bodies, plan = _invented(monkeypatch)
    public = links.scoring_links(bodies, plan)
    assert public == {"original": COUNTS, "repeat": COUNTS}
    assert PRIVATE not in json.dumps(public)
    for counters in public.values():
        assert counters["source_provenance_verified"] is False
        assert type(counters["blocked_calls"]) is int


@pytest.mark.parametrize(
    "fault",
    [
        "pin",
        "metadata",
        "manifest",
        "source",
        "release",
        "report",
        "guard",
        "role",
        "events",
        "returns",
        "provenance",
    ],
)
def test_one_broken_link_refuses_the_entire_pair(monkeypatch, fault):
    bodies, plan = _invented(monkeypatch)
    repeat = bodies[_path(SCORE, "-repeat", "request")]
    audit = bodies[_path(SCORE, "-repeat", "audit")]
    observation = audit["final_observation"]
    if fault == "pin":
        path = _path(TRAIN, "-repeat", "request")
        size, digest = plan[path]
        plan[path] = (size + 1, digest)
    elif fault == "metadata":
        bodies[_path(TRAIN, "-repeat", "audit")]["elapsed_seconds"] = 0.75
    elif fault == "manifest":
        bodies[_path(TRAIN, "", "request")]["manifest"] = {"synthetic": "other"}
    elif fault == "source":
        bodies[_path(TRAIN, "", "request")]["source_sha256"] = {PRIVATE: "1" * 64}
    elif fault == "release":
        repeat["reference_report"]["final_release_authorized"] = 0
    elif fault == "report":
        audit["reference_report_sha256"] = "f" * 64
    elif fault == "guard":
        repeat["manifest"]["global_live_state_after_final_required"] = 1
    elif fault == "role":
        repeat["complete_independent_final_required"] = False
    elif fault == "events":
        observation["source_events"][-1]["field"] = "test_input"
    elif fault == "returns":
        observation["prediction_events"][-1]["returned"] = 1
    else:
        observation["source_provenance_verified"] = 0
    with pytest.raises(ValueError) as refusal:
        links.scoring_links(bodies, plan)
    assert PRIVATE not in str(refusal.value)
