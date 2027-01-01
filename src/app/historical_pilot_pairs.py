"""Link two historical development pilots without exposing the saved worker bodies."""

from __future__ import annotations

from hashlib import sha256

from src.app import historical_gating_rows as gating
from src.app import historical_replay_rows as replay
from src.app.historical_factor_work import _canonical, _declaration
from src.app.historical_factor_work import _decode as _decode
from src.app.historical_p63_audit import Plan, Row, audit_summary

_PROJECT = {"gating": gating.project, "replay": replay.project}
_ARMS = {"gating": gating.ARMS, "replay": replay.ARMS}
_STEMS = {"gating": "gating-pilot", "replay": "replay-factor-pilot"}
_FILE_LIMIT = 128 * 1024
_BUNDLE_LIMIT = 256 * 1024


def _path(kind: str, suffix: str, role: str) -> str:
    stem = _STEMS[kind]
    return f"artifacts/runs/p63-{stem}{suffix}/{stem}.{role}.json"


def _admit(bodies: dict[str, bytes], plan: Plan) -> None:
    expected = {
        _path(kind, suffix, role)
        for kind in _STEMS
        for suffix in ("", "-repeat")
        for role in ("request", "result", "audit")
    }
    if (
        type(bodies) is not dict
        or type(plan) is not dict
        or bodies.keys() != expected
        or plan.keys() != expected
    ):
        raise ValueError("expected all twelve pilot members")
    total = 0
    for path in expected:
        raw = bodies[path]
        pin = plan[path]
        if (
            type(pin) is not tuple
            or len(pin) != 2
            or type(pin[0]) is not int
            or not 0 < pin[0] <= _FILE_LIMIT
            or type(pin[1]) is not str
            or type(raw) is not bytes
            or len(raw) != pin[0]
            or sha256(raw).hexdigest() != pin[1]
        ):
            raise ValueError("pilot byte identity differs")
        total += len(raw)
    if total > _BUNDLE_LIMIT:
        raise ValueError("pilot pair input ceiling exceeded")
    for kind in _STEMS:
        if bodies[_path(kind, "", "result")] != bodies[_path(kind, "-repeat", "result")]:
            raise ValueError("pilot result bytes differ across attempts")


def _worker(kind: str, bodies: dict[str, bytes], plan: Plan, suffix: str) -> tuple[Row, Row]:
    request_path = _path(kind, suffix, "request")
    result_path = _path(kind, suffix, "result")
    request = _decode(bodies[request_path])
    audit = _decode(bodies[_path(kind, suffix, "audit")])
    if (
        audit["request_sha256"] != plan[request_path][1]
        or audit["result_sha256"] != plan[result_path][1]
    ):
        raise ValueError("pilot worker linkage differs")

    # The private worker declarations stay with each attempt. Neither pilot measured RSS.
    summary = audit_summary(f"p63-{_STEMS[kind]}", request, audit, plan)
    work = "planned_wake_updates" if kind == "gating" else "planned_optimizer_updates"
    return request, {
        "elapsed_seconds": summary["elapsed_seconds"],
        "wall_limit_seconds": summary["wall_limit_seconds"],
        "seed_count": summary["seed_count"],
        "cell_count": summary["cell_count"],
        work: summary[work],
        "process_rss": None,
    }


def _family(kind: str, bodies: dict[str, bytes], plan: Plan) -> Row:
    request, original = _worker(kind, bodies, plan, "")
    repeated, repeat = _worker(kind, bodies, plan, "-repeat")
    if _declaration(request) != _declaration(repeated):
        raise ValueError("pilot worker declarations differ")

    # Both audit links bind identical result bytes. Decode and project them only once.
    result = _decode(bodies[_path(kind, "", "result")])
    manifest = request["manifest"]
    if (
        result.keys() != {"protocol_id", "manifest", "final_released", "seed_results"}
        or result["protocol_id"] != manifest["protocol_id"]
        or _canonical(result["manifest"]) != _canonical(manifest)
        or result["final_released"] is not False
        or _canonical(manifest["seeds"]) != _canonical(gating.SEEDS)
        or manifest["arms"] != list(_ARMS[kind])
        or type(result["seed_results"]) is not list
        or len(result["seed_results"]) != original["seed_count"]
    ):
        raise ValueError("pilot role, manifest or release seal differs")

    rows = _PROJECT[kind](result)
    if type(rows) is not list or len(rows) != original["cell_count"]:
        raise ValueError("incomplete pilot cell projection")
    return {"original": original, "repeat": repeat, "rows": rows}


def build_view(bodies: dict[str, bytes], plan: Plan) -> Row:
    """Verify the caller's frozen pilot register subset before interpreting any role."""
    _admit(bodies, plan)
    try:
        families = {kind: _family(kind, bodies, plan) for kind in _STEMS}
    except (
        AttributeError,
        KeyError,
        IndexError,
        OverflowError,
        TypeError,
        RecursionError,
        ValueError,
    ):
        # Never forward worker-supplied host details, commands or parser excerpts.
        raise ValueError("invalid historical pilot pair") from None
    return {
        "schema_id": "p63-pilot-pairs-v1",
        "families": families,
        "scope": {
            "historical_only": True,
            "outer_selection_scored": True,
            "pre_freeze_exposure": "replay_score_preview_before_source_and_adapter_hashes",
            "final_released": False,
            "repeat_adds_replications": False,
            "costs_per_worker": True,
        },
        "pins": {name: {"bytes": size, "sha256": digest} for name, (size, digest) in plan.items()},
    }
