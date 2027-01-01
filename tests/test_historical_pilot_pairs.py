"""In-memory pilot pair links. No register, files, observations or model calls."""

from hashlib import sha256
import json
from typing import Any

import pytest
from test_p63_audit_links import LABELS, PILOT, PRIVATE, REPLAY, _encode, _pair

from src.app import historical_pilot_pairs as pairs

Row = dict[str, Any]
Plan = dict[str, tuple[int, str]]


def _pin(raw: bytes) -> tuple[int, str]:
    return len(raw), sha256(raw).hexdigest()


def _invented(fault: str = "") -> tuple[dict[str, bytes], Plan]:
    bodies: dict[str, bytes] = {}
    plan: Plan = {}
    for family, key in ((PILOT, "gating"), (REPLAY, "replay")):
        for attempt in ("original", "repeat"):
            request, audit = _pair(family, plan, attempt=attempt)
            manifest = request["manifest"]
            manifest.update(seeds=[41, 43, 59], arms=list(pairs._ARMS[key]))
            request["manifest_sha256"] = _pin(_encode(manifest))[1]
            result: Row = {
                "manifest": manifest,
                "protocol_id": manifest["protocol_id"],
                "final_released": False,
                "seed_results": [{"opaque": PRIVATE} for _ in range(3)],
            }
            last = family == REPLAY and attempt == "repeat"
            if family == REPLAY:
                if fault == "release":
                    result["final_released"] = 0
                elif fault == "manifest":
                    result["manifest"] = {**manifest, "seeds": [41, 43, 61]}
            if last and fault == "drift":
                request["adapter_sha256"] = "0" * 64
            req, res = _encode(request), _encode(result)
            if last and fault == "repeat":
                res += b" "
            if family == REPLAY and fault == "duplicate":
                res = b'{"final_released":false,' + res[1:]
            audit.update(request_sha256=_pin(req)[1], result_sha256=_pin(res)[1])
            if last:
                if fault == "request":
                    audit["request_sha256"] = plan[LABELS[REPLAY, "original", "request"]][1]
                elif fault == "result":
                    audit["result_sha256"] = audit["request_sha256"]
                elif fault == "rss":
                    audit["process_rss"] = {}
            for kind, raw in (("request", req), ("result", res), ("audit", _encode(audit))):
                assert 0 < len(raw) <= 2048
                name = LABELS[family, attempt, kind]
                bodies[name] = raw
                plan[name] = _pin(raw)
    assert len(plan) == len(bodies) == 12
    return bodies, plan


@pytest.fixture
def projected(monkeypatch):
    calls = []

    def port(key):
        def rows(result):
            calls.append(key)
            assert result["manifest"]["arms"] == list(pairs._ARMS[key])
            return [{"index": i} for i in range(3 * len(pairs._ARMS[key]))]

        return rows

    for key in ("gating", "replay"):
        monkeypatch.setitem(pairs._PROJECT, key, port(key))
    return calls


def test_checked_pilot_views_separate_attempts_and_omit_private_inputs(projected):
    bodies, plan = _invented()
    view = pairs.build_view(bodies, plan)
    assert view["schema_id"] == "p63-pilot-pairs-v1"
    assert sorted(projected) == ["gating", "replay"]
    assert view["pins"] == {
        name: {"bytes": size, "sha256": digest} for name, (size, digest) in plan.items()
    }
    scope = view["scope"]
    assert scope["historical_only"] is scope["outer_selection_scored"] is True
    assert scope["pre_freeze_exposure"] == "replay_score_preview_before_source_and_adapter_hashes"
    assert scope["final_released"] is scope["repeat_adds_replications"] is False
    assert scope["costs_per_worker"] is True
    for key, count, charge, expected in (
        ("gating", 9, "planned_wake_updates", 216),
        ("replay", 24, "planned_optimizer_updates", 684),
    ):
        family = view["families"][key]
        assert family["rows"] == [{"index": i} for i in range(count)]
        for attempt, elapsed in (("original", 0.25), ("repeat", 0.75)):
            worker = family[attempt]
            assert worker["elapsed_seconds"] == elapsed and worker["process_rss"] is None
            assert worker["cell_count"] == count and worker[charge] == expected
    public = json.dumps(view, allow_nan=False)
    for field in (PRIVATE, "seed_results", "command", "source_sha256", "started_utc"):
        assert field not in public


@pytest.mark.parametrize("fault", ["missing", "digest", "file_limit", "total_limit", "repeat"])
def test_entire_byte_set_precedes_any_parse(monkeypatch, projected, fault):
    bodies, plan = _invented(fault)
    last = LABELS[REPLAY, "repeat", "audit"]
    if fault == "missing":
        del bodies[last]
        del plan[last]
    elif fault == "digest":
        bodies[last] = b"!" + bodies[last][1:]
    elif fault == "file_limit":
        bodies[last] = bodies[last].ljust(128 * 1024 + 1)
        plan[last] = _pin(bodies[last])
    elif fault == "total_limit":
        for name in (path for path in bodies if path.endswith(".request.json")):
            bodies[name] = bodies[name].ljust(66 * 1024)
            plan[name] = _pin(bodies[name])
    assert sum(map(len, bodies.values())) < 320 * 1024
    monkeypatch.setattr(pairs, "_decode", lambda raw: pytest.fail("incomplete byte admission"))
    with pytest.raises(ValueError):
        pairs.build_view(bodies, plan)
    assert not projected


@pytest.mark.parametrize(
    "fault", ["release", "manifest", "drift", "duplicate", "request", "result", "rss", "short"]
)
def test_rebound_synthetic_bytes_still_require_valid_links_and_all_rows(
    monkeypatch, projected, fault
):
    bodies, plan = _invented(fault)
    if fault == "short":
        monkeypatch.setitem(pairs._PROJECT, "replay", lambda result: [{"index": 0}] * 23)
    with pytest.raises(ValueError) as refusal:
        pairs.build_view(bodies, plan)
    assert PRIVATE not in str(refusal.value)
