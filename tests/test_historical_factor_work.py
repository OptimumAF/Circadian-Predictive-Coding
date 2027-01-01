"""Projection boundaries for six fabricated train-only declarations."""

from hashlib import sha256
import json
from typing import Any

import pytest
from test_p63_audit_links import COMBINED, LABELS, PARENT, PRIVATE, SCHEDULE, _encode, _pair

from src.app import historical_factor_work as projection

Row = dict[str, Any]
Plan = dict[str, tuple[int, str]]
FAMILIES = {"schedule": SCHEDULE, "combined": COMBINED, "parent": PARENT}
CELLS = {"schedule": 33, "combined": 51, "parent": 24}
COUNTS = {
    "a_train": 72,
    "a_inner_guard": 24,
    "a_outer_selection": 24,
    "b_train": 36,
    "b_inner_guard": 12,
    "b_outer_selection": 12,
}


def _identity(data: bytes) -> tuple[int, str]:
    assert 0 < len(data) <= 8192
    return len(data), sha256(data).hexdigest()


def _result(manifest: Row, updates: int) -> Row:
    return {
        "manifest": manifest,
        "protocol_id": manifest["protocol_id"],
        "outer_selection_scored": False,
        "final_released": False,
        "seed_results": [
            {
                "seed": seed,
                "final_released": False,
                "role_counts": COUNTS.copy(),
                "role_hashes": {
                    key: sha256(f"{seed}:{key}".encode()).hexdigest() for key in COUNTS
                },
                "opportunities": [],
                "executed_optimizer_updates": updates // 3,
                "methods": [
                    {"name": arm} if isinstance(arm, str) else arm.copy()
                    for arm in manifest["arms"]
                ],
            }
            for seed in manifest["seeds"]
        ],
    }


def _change_result(result: Row, fault: str):
    seeds = result["seed_results"]
    if fault == "released":
        result["final_released"] = True
    elif fault == "scored":
        result["outer_selection_scored"] = 0
    elif fault == "seed_release":
        seeds[-1]["final_released"] = True
    elif fault == "protocol":
        result["protocol_id"] = "different"
    elif fault == "manifest":
        result["manifest"] = {**result["manifest"], "seeds": [True, 2, 3]}
    elif fault == "seed_order":
        seeds.reverse()
    elif fault == "arm_order":
        seeds[-1]["methods"].reverse()
    elif fault == "role_count":
        seeds[-1]["role_counts"]["b_train"] = 35
    elif fault == "role_hash":
        hashes = seeds[-1]["role_hashes"]
        hashes["a_train"] = hashes["b_train"]
    elif fault == "charged":
        seeds[-1]["executed_optimizer_updates"] += 1
    elif fault == "private":
        seeds[-1]["methods"][-1]["command"] = PRIVATE


def _invented(fault: str = "") -> tuple[dict[str, bytes], Plan]:
    bodies: dict[str, bytes] = {}
    plan: Plan = {}
    for family in FAMILIES.values():
        for attempt in ("original", "repeat"):
            request, audit = _pair(family, plan, attempt=attempt)
            manifest = request["manifest"]
            manifest["arms"] = [
                f"a{i}" if family == SCHEDULE else {"name": f"a{i}"} for i in manifest["arms"]
            ]
            request["manifest_sha256"] = _identity(_encode(manifest))[1]
            result = _result(manifest, audit["work"]["executed_optimizer_updates"])
            last = family == PARENT and attempt == "repeat"
            if family == PARENT:
                _change_result(result, fault)
            if last:
                if fault == "drift":
                    request["adapter_sha256"] = "0" * 64
                elif fault == "work":
                    audit["work"]["rolled_back_events"] = 1
                    audit["work"]["accepted_own_sleep_events"] -= 1
                elif fault == "rss":
                    audit["process_rss"]["sample_count"] = True
            request_body = _encode(request)
            result_body = _encode(result)
            if family == PARENT and fault == "duplicate":
                result_body = b'{"final_released":false,' + result_body[1:]
            if last and fault == "repeat":
                result_body += b" "
            audit.update(
                request_sha256=_identity(request_body)[1], result_sha256=_identity(result_body)[1]
            )
            if last and fault == "request":
                audit["request_sha256"] = plan[LABELS[family, "original", "request"]][1]
            if last and fault == "result":
                audit["result_sha256"] = audit["request_sha256"]
            for role, body in (
                ("request", request_body),
                ("result", result_body),
                ("audit", _encode(audit)),
            ):
                path = LABELS[family, attempt, role]
                bodies[path] = body
                plan[path] = _identity(body)
    assert len(plan) == len(bodies) == 18
    return bodies, plan


@pytest.fixture
def boundaries(monkeypatch):
    calls: list[tuple[str, Row]] = []

    def rows(result, work):
        kind = result["protocol_id"].split("_")[1]
        calls.append((kind, work))
        return [
            {"seed": seed["seed"], "arm": method["name"]}
            for seed in result["seed_results"]
            for method in seed["methods"]
        ]

    for kind in FAMILIES:
        monkeypatch.setitem(projection._ROWS, kind, rows)
    return calls


def test_projects_all_links_with_distinct_costs_and_unchanged_preflight_results(boundaries):
    bodies, plan = _invented()
    view = projection.build_view(bodies, plan)
    assert list(view["families"]) == list(FAMILIES)
    scope = view["scope"]
    assert scope["schema_id"] == "p63_historical_factor_work_view_v1"
    assert scope["historical_only"] is True
    assert scope["outer_selection_scored"] is scope["final_released"] is False
    assert scope["repeat_adds_replications"] is False
    assert view["pins"] == {
        name: {"bytes": size, "sha256": digest} for name, (size, digest) in plan.items()
    }
    assert [kind for kind, work in boundaries] == list(FAMILIES)
    for kind, family in FAMILIES.items():
        group = view["families"][kind]
        assert len(group["rows"]) == CELLS[kind]
        assert group["result"] == json.loads(bodies[LABELS[family, "original", "result"]])
        for attempt in ("original", "repeat"):
            summary = group[attempt]
            assert summary["elapsed_seconds"] == (0.25 if attempt == "original" else 0.75)
            assert summary["process_rss"]["peak_bytes"] == 64
            assert summary["cell_count"] == CELLS[kind]
            for role in ("request", "result", "audit"):
                assert summary[f"{role}_sha256"] == plan[LABELS[family, attempt, role]][1]
            assert summary["work"] == dict(boundaries)[kind]
    public = json.dumps(view, allow_nan=False)
    assert PRIVATE not in public and '"pid"' not in public and '"command"' not in public


@pytest.mark.parametrize("fault", ["missing", "extra", "wrong_length", "wrong_hash", "total"])
def test_admit_all_bytes_before_any_decode(monkeypatch, boundaries, fault):
    bodies, plan = _invented()
    last = LABELS[PARENT, "repeat", "audit"]
    size, digest = plan[last]
    if fault == "missing":
        del bodies[last]
    elif fault == "extra":
        plan["unexpected"] = (1, "a" * 64)
    elif fault == "wrong_length":
        plan[last] = (size + 1, digest)
    elif fault == "wrong_hash":
        plan[last] = (size, "a" * 64)
    else:
        monkeypatch.setattr(projection, "_MAX_TOTAL", sum(map(len, bodies.values())) - 1)
    monkeypatch.setattr(
        projection, "_decode", lambda raw: pytest.fail("decode before full admission")
    )
    with pytest.raises(ValueError):
        projection.build_view(bodies, plan)
    assert boundaries == []


@pytest.mark.parametrize(
    "fault",
    [
        "released",
        "scored",
        "seed_release",
        "protocol",
        "manifest",
        "seed_order",
        "arm_order",
        "drift",
        "work",
        "rss",
        "repeat",
        "private",
        "duplicate",
        "request",
        "result",
        "charged",
        "role_count",
        "role_hash",
    ],
)
def test_refuse_rebound_bodies_with_invalid_attempt_or_seal(boundaries, fault):
    bodies, plan = _invented(fault)
    with pytest.raises(ValueError):
        projection.build_view(bodies, plan)
