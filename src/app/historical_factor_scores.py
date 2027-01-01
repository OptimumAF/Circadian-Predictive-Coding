"""Bind the P6.3 development scores to their saved training gates and printed spreads."""

from __future__ import annotations

from hashlib import sha256
import json
import re

from src.app.historical_combined_work import work_rows as combined_work
from src.app.historical_factor_endpoints import endpoints
from src.app.historical_factor_spreads import spreads
from src.app.historical_factor_work import _check_result, _declaration, _decode
from src.app.historical_p63_audit import Plan, Row, audit_summary
from src.app.historical_parent_work import work_rows as parent_work
from src.app.historical_schedule_work import work_rows as schedule_work

# Tracked development-results Markdown at 4991310a. Identifiers refer to canonical LF bytes.
GUIDES = {
    "schedule": (13_669, "2ecb6117679e0d3249c588ae5f08616542fcee5271fbe32c5e66a70a8b408be8"),
    "combined": (28_989, "d20627c82a1d25df13974cd42ad41e1e0fe8f37ed9515f46e7a1973142921697"),
    "parent": (22_028, "82d0f61980a357a2df94142b66cd1021ed66734a042dc1599ceb6a3d2579708a"),
}
_WORK = {"schedule": schedule_work, "combined": combined_work, "parent": parent_work}
_COUNTS = {"schedule": (33, 9), "combined": (51, 22), "parent": (24, 20)}
_FILE_LIMIT = 5 * 1024**2
_TOTAL_LIMIT = 18 * 1024**2
_GUIDE_LIMIT = 128 * 1024


def _path(kind: str, suffix: str, role: str, *, stage: str = "development") -> str:
    stem = f"{kind}-factor-{stage}"
    return f"artifacts/runs/p63-{stem}{suffix}/{stem}.{role}.json"


def _pin(raw: bytes) -> tuple[int, str]:
    return len(raw), sha256(raw).hexdigest()


def _admit(bodies: dict[str, bytes], plan: Plan, guides: dict[str, bytes]) -> dict[str, bytes]:
    roles = ("request", "result", "audit")
    files = {
        _path(kind, suffix, role)
        for kind in _COUNTS
        for suffix in ("", "-repeat")
        for role in roles
    }
    references = {_path(kind, "", role, stage="preflight") for kind in _COUNTS for role in roles}
    if (
        type(bodies) is not dict
        or type(plan) is not dict
        or type(guides) is not dict
        or bodies.keys() != files
        or plan.keys() != files | references
        or guides.keys() != _COUNTS.keys()
    ):
        raise ValueError("expected the development pairs and original preflight identities")

    total = 0
    for name, pin in plan.items():
        if (
            type(pin) is not tuple
            or len(pin) != 2
            or type(pin[0]) is not int
            or not 0 < pin[0] <= _FILE_LIMIT
            or type(pin[1]) is not str
            or not re.fullmatch("[0-9a-f]{64}", pin[1])
        ):
            raise ValueError("invalid registered factor identity")
        if name in files:
            body = bodies[name]
            if type(body) is not bytes or len(body) != pin[0] or _pin(body) != pin:
                raise ValueError("development identity differs")
            total += len(body)
    if total > _TOTAL_LIMIT:
        raise ValueError("development input ceiling exceeded")

    texts = {}
    for kind in _COUNTS:
        if bodies[_path(kind, "", "result")] != bodies[_path(kind, "-repeat", "result")]:
            raise ValueError("development result bytes differ on repeat")
        raw = guides[kind]
        if type(raw) is not bytes or not 0 < len(raw) <= _GUIDE_LIMIT:
            raise ValueError("invalid tracked guide size")
        lf = raw.replace(b"\r\n", b"\n")
        if (
            b"\r" in lf
            or (raw != lf and raw != lf.replace(b"\n", b"\r\n"))
            or _pin(lf) != GUIDES[kind]
        ):
            raise ValueError("development guide identity differs")
        texts[kind] = lf
    return texts


def _worker(kind: str, suffix: str, bodies: dict[str, bytes], plan: Plan) -> tuple[Row, Row]:
    request_path = _path(kind, suffix, "request")
    request = _decode(bodies[request_path])
    audit = _decode(bodies[_path(kind, suffix, "audit")])
    if (
        audit["request_sha256"] != plan[request_path][1]
        or audit["result_sha256"] != plan[_path(kind, suffix, "result")][1]
    ):
        raise ValueError("development worker linkage differs")
    summary = audit_summary(f"p63-{kind}-factor-development", request, audit, plan)
    # Only paid work and public process counters. Omit the local executable and host details.
    worker = {
        key: summary[key]
        for key in (
            "elapsed_seconds",
            "wall_limit_seconds",
            "max_process_rss_bytes",
            "process_rss",
            "seed_count",
            "cell_count",
            "outer_evaluations",
            "outer_examples",
            "decision_count",
            "planned_wake_optimizer_updates",
            "maximum_executed_optimizer_updates",
            "work",
        )
    }
    return request, worker


def _train_gate(kind: str, result: Row, request: Row, plan: Plan, attempt: Row) -> Row:
    if (
        result.keys()
        != {
            "protocol_id",
            "metric_contract_id",
            "reference_sha256",
            "train_facts",
            "scored_seeds",
            "outer_selection_scored",
            "final_released",
        }
        or result["protocol_id"] != request["protocol_id"]
        or result["metric_contract_id"] != request["metric_contract_id"]
        or result["reference_sha256"] != request["reference_sha256"]
        or result["outer_selection_scored"] is not True
        or result["final_released"] is not False
    ):
        raise ValueError("development result scope differs")

    # All three preflight writers use the same two-space, sorted UTF-8 JSON and final LF.
    # Bind only the embedded facts to that original identity. Do not open a preflight file.
    facts = result["train_facts"]
    encoded = json.dumps(facts, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if _pin(encoded.encode()) != plan[_path(kind, "", "result", stage="preflight")]:
        raise ValueError("embedded preflight identity differs")
    manifest = request["manifest"]
    _check_result(
        facts, manifest, {"protocol_id": manifest["protocol_id"], "work": attempt["work"]}
    )
    if [row["seed"] for row in result["scored_seeds"]] != manifest["seeds"]:
        raise ValueError("development and training seed order differ")
    return facts


def _family(kind: str, bodies: dict[str, bytes], plan: Plan, guide: bytes) -> Row:
    request, original = _worker(kind, "", bodies, plan)
    repeated, repeat = _worker(kind, "-repeat", bodies, plan)
    if _declaration(request) != _declaration(repeated) or original["work"] != repeat["work"]:
        raise ValueError("repeated development declaration or work differs")

    result = _decode(bodies[_path(kind, "", "result")])
    facts = _train_gate(kind, result, request, plan, original)
    work = _WORK[kind](facts, original["work"])
    scored = endpoints(kind, result, request)
    cells, pairs = scored["cells"], scored["pairs"]
    size, count = _COUNTS[kind]
    if (
        len(cells) != size
        or len(pairs) != 3 * count
        or [(row["seed"], row["arm"]) for row in work]
        != [(cell["seed"], cell["arm"]) for cell in cells]
    ):
        raise ValueError("paid work and scored order differ")
    published = spreads(kind, guide, pairs)
    if len(published) != count:
        raise ValueError("incomplete historical spread transcription")
    return {
        "original": original,
        "repeat": repeat,
        "cells": cells,
        "pairs": pairs,
        "work": work,
        "spreads": published,
    }


def _pins(plan: Plan) -> Row:
    return {name: {"bytes": size, "sha256": digest} for name, (size, digest) in plan.items()}


def build_view(bodies: dict[str, bytes], plan: Plan, guides: dict[str, bytes]) -> Row:
    """Bind all declared bytes before decoding. Preflight files enter as register pins only."""
    texts = _admit(bodies, plan, guides)
    try:
        families = {kind: _family(kind, bodies, plan, texts[kind]) for kind in _COUNTS}
    except (
        AttributeError,
        KeyError,
        IndexError,
        OverflowError,
        TypeError,
        RecursionError,
        ValueError,
    ):
        # Keep worker paths, commands, private method details and parser excerpts out of errors.
        raise ValueError("invalid historical factor development links or fields") from None
    return {
        "schema_id": "p63-factor-scores-v1",
        "pins": _pins(plan),
        "guides": _pins(GUIDES),
        "families": families,
        "scope": {
            "historical_only": True,
            "outer_selection_scored": True,
            "final_released": False,
            "repeat_adds_replications": False,
            "preflight_files_read": 0,
            "spreads": "published_means_and_sample_sd_without_recalculation",
            "worker_cost_scope": "whole_process_sampled_rss_not_per_arm",
        },
    }
