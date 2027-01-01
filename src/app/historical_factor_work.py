"""Admit the archived P6.3 train-only triples before exposing their recorded work."""

from __future__ import annotations

import json
import math
import re
from hashlib import sha256
from typing import Any

from src.app.historical_combined_work import work_rows as combined_rows
from src.app.historical_p63_audit import Plan, Row, audit_summary
from src.app.historical_parent_work import work_rows as parent_rows
from src.app.historical_schedule_work import work_rows as schedule_rows

_ROWS = {"schedule": schedule_rows, "combined": combined_rows, "parent": parent_rows}
_METADATA = {"started_utc", "platform", "processor", "python_version", "numpy_version", "command"}
_ROLES = {
    "a_train": 72,
    "a_inner_guard": 24,
    "a_outer_selection": 24,
    "b_train": 36,
    "b_inner_guard": 12,
    "b_outer_selection": 12,
}
_MAX_BODY = 4_635_365
_MAX_TOTAL = 16_444_347


def _path(kind: str, suffix: str, role: str) -> str:
    stem = f"{kind}-factor-preflight"
    return f"artifacts/runs/p63-{stem}{suffix}/{stem}.{role}.json"


def _admit(bodies: dict[str, bytes], plan: Plan) -> None:
    expected = {
        _path(kind, suffix, role)
        for kind in _ROWS
        for suffix in ("", "-repeat")
        for role in ("request", "result", "audit")
    }
    if (
        type(bodies) is not dict
        or type(plan) is not dict
        or bodies.keys() != expected
        or plan.keys() != expected
    ):
        raise ValueError("expected the complete three-family preflight set")
    total = 0
    for name, identity in plan.items():
        body = bodies[name]
        if (
            type(identity) is not tuple
            or len(identity) != 2
            or type(identity[0]) is not int
            or not 0 < identity[0] <= _MAX_BODY
            or type(identity[1]) is not str
            or type(body) is not bytes
            or len(body) != identity[0]
            or sha256(body).hexdigest() != identity[1]
        ):
            raise ValueError("historical factor byte pin differs")
        total += len(body)
    if total > _MAX_TOTAL:
        raise ValueError("factor preflight input ceiling exceeded")
    for kind in _ROWS:
        if bodies[_path(kind, "", "result")] != bodies[_path(kind, "-repeat", "result")]:
            raise ValueError("historical train-only repeat differs")


def _unique(pairs: list[tuple[str, Any]]) -> Row:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate factor record field")
    return row


def _finite(token: str) -> float:
    number = float(token)
    if not math.isfinite(number):
        raise ValueError("nonfinite factor record")
    return number


def _decode(raw: bytes) -> Row:
    value = json.loads(
        raw.decode("utf-8"), object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite
    )
    if type(value) is not dict:
        raise ValueError("expected a factor object")
    return value


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _declaration(request: Row) -> str:
    # Repetitions may differ in host metadata and the interpreter's local path.
    command = request["command"]
    if type(command) is not list or not command or any(type(part) is not str for part in command):
        raise ValueError("malformed worker invocation")
    fixed = {key: value for key, value in request.items() if key not in _METADATA}
    fixed["command"] = command[1:]
    return _canonical(fixed)


def _public_facts(value: Any) -> None:
    """Reject misplaced worker metadata before retaining nested method facts."""
    if isinstance(value, dict):
        if value.keys() & {"pid", "command", "processor", "platform", "started_utc"}:
            raise ValueError("worker metadata inside train facts")
        for field in ("final_released", "outer_selection_scored"):
            if field in value and value[field] is not False:
                raise ValueError("factor evaluation seal differs")
        for item in value.values():
            _public_facts(item)
    elif isinstance(value, list):
        for item in value:
            _public_facts(item)


def _check_result(result: Row, manifest: Row, summary: Row) -> None:
    _public_facts(result)
    if (
        result.keys()
        != {"protocol_id", "manifest", "seed_results", "outer_selection_scored", "final_released"}
        or result["protocol_id"] != summary["protocol_id"]
        or result["outer_selection_scored"] is not False
        or result["final_released"] is not False
        or _canonical(result["manifest"]) != _canonical(manifest)
    ):
        raise ValueError("historical training protocol, manifest or release seal differs")
    seeds = manifest["seeds"]
    arms = [arm if type(arm) is str else arm["name"] for arm in manifest["arms"]]
    if (
        any(type(seed) is not int for seed in seeds)
        or len(set(seeds)) != 3
        or any(type(arm) is not str or not arm for arm in arms)
        or len(set(arms)) != len(arms)
        or type(result["seed_results"]) is not list
    ):
        raise ValueError("incomplete historical seed or arm declarations")
    executed = 0
    for row, seed in zip(result["seed_results"], seeds, strict=True):
        counts = row["role_counts"]
        hashes = row["role_hashes"]
        if (
            row.keys()
            != {
                "seed",
                "role_counts",
                "role_hashes",
                "methods",
                "opportunities",
                "executed_optimizer_updates",
                "final_released",
            }
            or type(row["seed"]) is not int
            or row["seed"] != seed
            or row["final_released"] is not False
            or _canonical(counts) != _canonical(_ROLES)
            or hashes.keys() != _ROLES.keys()
            or any(not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in hashes.values())
            or len(set(hashes.values())) != 6
            or type(row["methods"]) is not list
            or [method["name"] for method in row["methods"]] != arms
            or type(row["executed_optimizer_updates"]) is not int
            or row["executed_optimizer_updates"] < 0
        ):
            raise ValueError("historical factor roles, seed or arm order differ")
        executed += row["executed_optimizer_updates"]
    if executed != summary["work"]["executed_optimizer_updates"]:
        raise ValueError("historical seed and process work differ")


def _family(kind: str, bodies: dict[str, bytes], plan: Plan) -> Row:
    summaries: dict[str, Row] = {}
    declarations = []
    for name, suffix in (("original", ""), ("repeat", "-repeat")):
        request_path = _path(kind, suffix, "request")
        audit_path = _path(kind, suffix, "audit")
        result_path = _path(kind, suffix, "result")
        request = _decode(bodies[request_path])
        audit = _decode(bodies[audit_path])
        if (
            audit["request_sha256"] != plan[request_path][1]
            or audit["result_sha256"] != plan[result_path][1]
        ):
            raise ValueError("historical worker linkage differs")
        declarations.append(_declaration(request))
        summaries[name] = {
            **audit_summary(f"p63-{kind}-factor-preflight", request, audit, plan),
            "request_sha256": plan[request_path][1],
            "result_sha256": plan[result_path][1],
            "audit_sha256": plan[audit_path][1],
        }
    original = summaries["original"]
    if declarations[0] != declarations[1] or original["work"] != summaries["repeat"]["work"]:
        raise ValueError("repeat worker declaration or work differs")
    # A single decode of the common result. Retain every opportunity and method fact.
    result = _decode(bodies[_path(kind, "", "result")])
    _check_result(result, request["manifest"], original)
    rows = _ROWS[kind](result, original["work"])
    if type(rows) is not list or len(rows) != original["cell_count"]:
        raise ValueError("incomplete historical factor rows")
    return {"result": result, **summaries, "rows": rows}


def build_view(bodies: dict[str, bytes], plan: Plan) -> dict[str, Any]:
    """Bind six saved worker triples in memory. The caller supplies the frozen register subset."""
    _admit(bodies, plan)
    try:
        families = {kind: _family(kind, bodies, plan) for kind in _ROWS}
    except (
        AttributeError,
        KeyError,
        IndexError,
        OverflowError,
        TypeError,
        RecursionError,
        ValueError,
    ):
        # Keep parser input, commands and host metadata out of public failures.
        raise ValueError("invalid historical factor work record") from None
    return {
        "families": families,
        "pins": {name: {"bytes": size, "sha256": digest} for name, (size, digest) in plan.items()},
        "scope": {
            "schema_id": "p63_historical_factor_work_view_v1",
            "historical_only": True,
            "outer_selection_scored": False,
            "final_released": False,
            "repeat_adds_replications": False,
            "worker_cost_scope": "whole_process_sampled_rss_not_per_arm",
        },
    }
