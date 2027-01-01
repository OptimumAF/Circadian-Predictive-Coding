"""Inert projections around invented development bytes and metadata-only references."""

from hashlib import sha256
import json
from typing import Any

import pytest
from test_historical_factor_work import _result
from test_p63_audit_links import COMBINED, LABELS, PARENT, PRIVATE, SCHEDULE, _encode, _pair

from src.app import historical_factor_scores as scores

Row = dict[str, Any]
Plan = dict[str, tuple[int, str]]
KINDS = {"schedule": SCHEDULE, "combined": COMBINED, "parent": PARENT}
SIZES = {"schedule": (33, 9), "combined": (51, 22), "parent": (24, 20)}


def _pin(raw: bytes) -> tuple[int, str]:
    assert 0 < len(raw) <= 16384
    return len(raw), sha256(raw).hexdigest()


def _pretty(row: Row) -> bytes:
    return (json.dumps(row, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")


def _invented(fault: str = "") -> tuple[dict[str, bytes], Plan, dict[str, bytes]]:
    bodies: dict[str, bytes] = {}
    plan: Plan = {}
    guides = {key: f"invented {key}\n".encode() for key in KINDS}
    for kind, preflight in KINDS.items():
        # None of the preflight reference bodies are supplied to the projection.
        for role in ("request", "result", "audit"):
            plan[LABELS[preflight, "original", role]] = _pin(f"{kind}-{role}".encode())
        family = preflight.replace("-preflight", "-development")
        for attempt in ("original", "repeat"):
            request, audit = _pair(family, plan, attempt=attempt)
            manifest = request["manifest"]
            manifest["arms"] = [
                f"a{i}" if kind == "schedule" else {"name": f"a{i}"} for i in manifest["arms"]
            ]
            request["manifest_sha256"] = _pin(_encode(manifest))[1]
            facts = _result(manifest, audit["work"]["executed_optimizer_updates"])
            reference = _pin(_pretty(facts))
            plan[LABELS[preflight, "original", "result"]] = reference
            request["reference_sha256"] = reference[1]
            if kind == "parent":
                for doc in (request, audit):
                    doc["reference_file_sha256"]["result"] = reference[1]
            else:
                audit["reference_sha256"] = reference[1]
            if kind != "schedule":
                count = SIZES[kind][1]
                request["paired_contrasts"] = [[f"l{i}", f"r{i}"] for i in range(count)]
                audit["contrast_count"] = 3 * count
            result = {
                "protocol_id": request["protocol_id"],
                "metric_contract_id": request["metric_contract_id"],
                "reference_sha256": reference[1],
                "train_facts": facts,
                "scored_seeds": [{"seed": seed} for seed in manifest["seeds"]],
                "outer_selection_scored": True,
                "final_released": False,
            }
            last = kind == "parent" and attempt == "repeat"
            if kind == "parent":
                if fault == "release":
                    result["final_released"] = 0
                elif fault == "nested":
                    facts["seed_results"][-1]["role_hashes"]["a_train"] = "a" * 64
            if last:
                if fault == "reference":
                    audit["reference_file_sha256"]["audit"] = "1" * 64
                elif fault == "drift":
                    request["adapter_sha256"] = "2" * 64
                elif fault == "work":
                    audit["work"]["accepted_own_sleep_events"] -= 1
                    audit["work"]["rolled_back_events"] += 1
            req = _encode(request)
            res = _encode(result) + (b" " if last and fault == "repeat" else b"")
            audit.update(request_sha256=_pin(req)[1], result_sha256=_pin(res)[1])
            if last and fault == "request":
                audit["request_sha256"] = plan[LABELS[family, "original", "request"]][1]
            for role, raw in (("request", req), ("result", res), ("audit", _encode(audit))):
                name = LABELS[family, attempt, role]
                bodies[name] = raw
                plan[name] = _pin(raw)
    assert len(plan) == 27 and len(bodies) == 18
    return bodies, plan, guides


def _rows(facts: Row) -> list[Row]:
    return [
        {"seed": row["seed"], "arm": method["name"]}
        for row in facts["seed_results"]
        for method in row["methods"]
    ]


@pytest.fixture
def ports(monkeypatch):
    calls: list[tuple[str, str]] = []

    def work_port(kind):
        def project(facts, work):
            assert work["executed_optimizer_updates"] == sum(
                row["executed_optimizer_updates"] for row in facts["seed_results"]
            )
            calls.append((kind, "work"))
            return _rows(facts)

        return project

    def project_endpoints(kind, result, request):
        assert result["train_facts"]["manifest"] == request["manifest"]
        calls.append((kind, "endpoints"))
        return {
            "cells": _rows(result["train_facts"]),
            "pairs": [{"pair": i} for i in range(3 * SIZES[kind][1])],
        }

    def project_spreads(kind, raw, pairs):
        assert raw == f"invented {kind}\n".encode()
        assert pairs == [{"pair": i} for i in range(3 * SIZES[kind][1])]
        calls.append((kind, "spreads"))
        return [{"original_text": "0.000000"} for _ in range(SIZES[kind][1])]

    for key in KINDS:
        monkeypatch.setitem(scores._WORK, key, work_port(key))
        monkeypatch.setitem(scores.GUIDES, key, _pin(f"invented {key}\n".encode()))
    monkeypatch.setattr(scores, "endpoints", project_endpoints)
    monkeypatch.setattr(scores, "spreads", project_spreads)
    return calls


def test_metadata_only_references_ordered_work_and_separate_workers(ports):
    bodies, plan, guides = _invented()
    view = scores.build_view(bodies, plan, guides)
    assert view["schema_id"] == "p63-factor-scores-v1"
    assert list(view["families"]) == list(KINDS)
    assert view["pins"] == {
        path: {"bytes": size, "sha256": digest} for path, (size, digest) in plan.items()
    }
    assert view["guides"] == {
        key: {"bytes": len(raw), "sha256": sha256(raw).hexdigest()} for key, raw in guides.items()
    }
    for key, (count, spreads) in SIZES.items():
        row = view["families"][key]
        assert len(row["cells"]) == count
        assert row["cells"] == row["work"]
        assert len(row["pairs"]) == 3 * spreads
        assert row["spreads"] == [{"original_text": "0.000000"}] * spreads
        assert row["original"]["elapsed_seconds"] == 0.25
        assert row["repeat"]["elapsed_seconds"] == 0.75
        assert row["original"]["work"] == row["repeat"]["work"]
        for stage in ("work", "endpoints", "spreads"):
            assert ports.count((key, stage)) == 1
    public = json.dumps(view, allow_nan=False)
    for field in (PRIVATE, "train_facts", "role_hashes", "command", "started_utc", '"pid"'):
        assert field not in public


@pytest.mark.parametrize("fault", ["preflight_body", "reference_pin", "guide", "repeat"])
def test_all_identities_before_decoding(monkeypatch, ports, fault):
    bodies, plan, guides = _invented(fault)
    ref = LABELS[PARENT, "original", "audit"]
    if fault == "preflight_body":
        bodies[ref] = b"parent-audit"
        assert plan[ref] == _pin(bodies[ref])
    elif fault == "reference_pin":
        del plan[ref]
    elif fault == "guide":
        guides["parent"] = b"invented parent!"
    monkeypatch.setattr(scores, "_decode", lambda raw: pytest.fail("premature parse"))
    with pytest.raises(ValueError):
        scores.build_view(bodies, plan, guides)
    assert not ports


@pytest.mark.parametrize(
    "fault", ["release", "nested", "reference", "request", "drift", "work", "misaligned"]
)
def test_rebound_development_bytes_still_require_consistent_history(monkeypatch, ports, fault):
    bodies, plan, guides = _invented(fault)
    if fault == "misaligned":
        project = scores._WORK["parent"]
        monkeypatch.setitem(scores._WORK, "parent", lambda facts, work: project(facts, work)[::-1])
    with pytest.raises(ValueError) as refusal:
        scores.build_view(bodies, plan, guides)
    assert PRIVATE not in str(refusal.value)
