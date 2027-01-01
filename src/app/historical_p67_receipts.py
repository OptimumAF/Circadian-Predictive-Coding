"""Cross-link four pinned process receipts without opening either result payload."""

from __future__ import annotations

from datetime import datetime, timedelta
from hashlib import sha256
import json
import re
from typing import Any

from src.app.historical_matrix_rows import FAMILIES
from src.app.historical_p67_scoring_links import scoring_links
from src.app.historical_resources import (
    _OBSERVATIONS as _OBSERVATIONS,
    _OBSERVED_UPDATES as _OBSERVED_UPDATES,
    _TOTALS as _TOTALS,
)

_Row = dict[str, Any]
_Plan = dict[str, tuple[int, str]]
_SEEDS = tuple((name, seed) for name, (seeds, _) in FAMILIES.items() for seed in seeds)
_PROTOCOLS = {
    "train": "continual_mechanism_confirmation_train_only_v1",
    "scored": "continual_mechanism_confirmation_final_scoring_v1",
}
_SOURCE_COUNTS = {"train": 78, "scored": 97}
_SCOPE = "622feead54f155521928341151c8496c23c02a54b355b1b3b1e0f68b76c5772f"
_LIMITS = {
    "max_optimizer_updates": 16000,
    "wall_limit_seconds": 600,
    "max_process_rss_bytes": 536870912,
    "rss_interval_seconds": 0.005,
}
_TRAIN_SUMMARY = {
    "family_count": 6,
    "family_seed_instances": 60,
    "distinct_confirmation_seeds": 50,
    "cell_count": 560,
    "wake_updates": 13440,
    "maximum_optimizer_updates": 15620,
    "maximum_guarded_attempts": 920,
    "final_evaluations": 1680,
    "final_examples": 67200,
    "contrast_count": 580,
}
_SCORED_SUMMARY = {
    "family_seed_rows": 60,
    "cells": 560,
    "pairs": 580,
    "final_role_views": 120,
    "final_calls": 1680,
    "final_examples": 67200,
    **_LIMITS,
}
_LINKS = {
    "train": {"scope_record_sha256", "adapter_sha256"},
    "scored": {"analysis_contract_sha256", "reference_report_sha256", "source_map_sha256"},
}
_ATTEMPTS = tuple((stage, attempt) for stage in _PROTOCOLS for attempt in ("original", "repeat"))


def _path(stage: str, attempt: str, role: str) -> str:
    stem = f"confirmation-{stage}"
    suffix = "-repeat" if attempt == "repeat" else ""
    return f"artifacts/runs/p67-{stem}{suffix}/{stem}.{role}.json"


def _compact(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _same(left: Any, right: Any, field: str) -> None:
    if _compact(left) != _compact(right):
        raise ValueError(f"confirmation receipt differs: {field}")


def _hash(value: Any) -> None:
    if type(value) is not str or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("invalid confirmation digest")


def _admit(bodies: dict[str, _Row], plan: _Plan) -> None:
    expected = {
        _path(stage, attempt, role)
        for stage, attempt in _ATTEMPTS
        for role in ("request", "audit", "result")
    }
    if plan.keys() != expected or bodies.keys() != {
        p for p in expected if not p.endswith(".result.json")
    }:
        raise ValueError("incomplete four-process confirmation receipts")
    for path, (size, digest) in plan.items():
        _hash(digest)
        if type(size) is not int or size <= 0:
            raise ValueError("invalid confirmation size")
        if path in bodies:
            if type(bodies[path]) is not dict:
                raise ValueError("expected a confirmation record")
            # Rebind only the eight admitted small objects to the exact pretty
            # writer's bytes. No reconstruction of the two large result pairs.
            raw = (
                json.dumps(bodies[path], indent=2, sort_keys=True, allow_nan=False) + "\n"
            ).encode()
            if (len(raw), sha256(raw).hexdigest()) != (size, digest):
                raise ValueError("confirmation receipt identity differs")
    for stage in _PROTOCOLS:
        if plan[_path(stage, "original", "result")] != plan[_path(stage, "repeat", "result")]:
            raise ValueError("confirmation result repeat differs")


def _bind(stage: str, request: _Row, audit: _Row, pins: dict[str, str]) -> str:
    train = stage == "train"
    links = {"manifest_sha256", "protocol_id", "source_sha256"} | _LINKS[stage]
    req_keys = {
        "schema_id",
        "manifest",
        "summary",
        "limits",
        "command",
        "environment",
        "started_utc",
        "outer_selection_scored",
    } | (
        {"final_released"} if train else {"reference_report", "complete_independent_final_required"}
    )
    audit_keys = {
        "schema_id",
        "status",
        "request_sha256",
        "result_sha256",
        "observed_updates",
        "work",
        "process_rss",
        "elapsed_seconds",
        "worker_elapsed_seconds",
    }
    if not train:
        audit_keys.update({"outer_selection_scored", "validation_scope", "final_observation"})
    if request.keys() != links | req_keys or audit.keys() != links | audit_keys:
        raise ValueError("confirmation request or audit fields differ")
    for role, record in (("request", request), ("audit", audit)):
        if (
            record["schema_id"] != f"p67_confirmation_{stage}_{role}_v1"
            or record["protocol_id"] != _PROTOCOLS[stage]
        ):
            raise ValueError("confirmation stage identity differs")
    for key in links:
        _same(request[key], audit[key], key)
    if (
        audit["status"] != "completed"
        or audit["request_sha256"] != pins["request_sha256"]
        or audit["result_sha256"] != pins["result_sha256"]
        or request["outer_selection_scored"] is not False
    ):
        raise ValueError("invalid role, status or worker linkage")
    if train:
        if request["final_released"] is not False or request["scope_record_sha256"] != _SCOPE:
            raise ValueError("training final seal or scope differs")
        _hash(request["adapter_sha256"])
    elif (
        request["complete_independent_final_required"] is not True
        or audit["outer_selection_scored"] is not False
        or audit["validation_scope"] != "bound_child_execution_and_complete_artifact_links"
    ):
        raise ValueError("scored role or validation scope differs")
    _same(request["summary"], _TRAIN_SUMMARY if train else _SCORED_SUMMARY, "planned work")
    _same(request["limits"], _LIMITS, "limits")
    manifest = request["manifest"]
    if request["manifest_sha256"] != sha256(_compact(manifest)).hexdigest():
        raise ValueError("confirmation manifest identity differs")
    declaration = manifest if train else manifest["train_manifest"]
    _same(
        {key: declaration[key] for key in _LIMITS},
        _LIMITS,
        "training manifest limits",
    )
    if (
        declaration["protocol_id"] != "continual_mechanism_confirmation_scope_v1"
        or declaration["score_role"] != "independent_confirmation_final_test"
        or declaration["global_train_gate_required"] is not True
        or declaration["uncertainty_contract_required_before_scoring"] is not True
    ):
        raise ValueError("training declaration changed")
    _same(declaration["role_counts"], [72, 24, 24, 36, 12, 12], "training role counts")
    return _sources(stage, request)


def _sources(stage: str, request: _Row) -> str:
    environment = request["environment"]
    command = request["command"]
    timestamp = datetime.fromisoformat(request["started_utc"])
    if (
        timestamp.utcoffset() != timedelta(0)
        or type(command) is not list
        or not command
        or any(type(arg) is not str or not arg for arg in command)
        or environment.keys() != {"python_version", "numpy_version", "platform", "processor"}
        or any(type(text) is not str for text in environment.values())
    ):
        raise ValueError("invalid historical process declaration")
    sources = request["source_sha256"]
    if type(sources) is not dict or len(sources) != _SOURCE_COUNTS[stage]:
        raise ValueError("historical source map coverage differs")
    for path, digest in sources.items():
        if (
            not path.startswith(("src/", "scripts/"))
            or not path.endswith(".py")
            or "\\" in path
            or any(part in {"", ".", ".."} for part in path.split("/"))
        ):
            raise ValueError("invalid bound source name")
        _hash(digest)
    identity = sha256(_compact(sources)).hexdigest()
    if stage == "scored" and request["source_map_sha256"] != identity:
        raise ValueError("scored source inventory differs")
    return identity


def _work(audit: _Row) -> _Row:
    work = audit["work"]
    if work.keys() != {"by_seed", "totals", "maximum_transient_width"}:
        raise ValueError("work inventory differs")
    _same(work["totals"], _TOTALS, "historical work totals")
    _same(work["maximum_transient_width"], 14, "transient width")
    _same(audit["observed_updates"], _OBSERVED_UPDATES, "observed optimizer work")
    rows = work["by_seed"]
    if type(rows) is not list:
        raise ValueError("invalid worker seed record")
    keys = {*_TOTALS, "maximum_transient_width"}
    for item, (family, seed) in zip(rows, _SEEDS, strict=True):
        if (
            item.keys() != keys | {"family", "seed"}
            or item["family"] != family
            or type(item["seed"]) is not int
            or item["seed"] != seed
            or any(type(item[key]) is not int or item[key] < 0 for key in keys)
            or item["executed_optimizer_updates"]
            != item["wake_updates"]
            + item["applied_replay_updates"]
            + item["rejected_executed_replay_updates"]
        ):
            raise ValueError("historical family or paid updates differ")
    _same({key: sum(item[key] for item in rows) for key in _TOTALS}, _TOTALS, "seed work")
    _same(max(item["maximum_transient_width"] for item in rows), 14, "seed peak")
    return {**work["totals"], "maximum_transient_width": work["maximum_transient_width"]}


def _process(audit: _Row, index: int) -> _Row:
    duration, worker, start, peak, samples = _OBSERVATIONS[index]
    elapsed = audit["elapsed_seconds"]
    child = audit["worker_elapsed_seconds"]
    if (
        type(elapsed) is not float
        or type(child) is not float
        or not 0 <= child <= elapsed
        or child >= _LIMITS["wall_limit_seconds"]
        or format(elapsed, ".7f") != duration
        or format(child, ".7f") != worker
    ):
        raise ValueError("historical process time differs")
    memory = audit["process_rss"]
    pid = memory["pid"]
    if type(pid) is not int or pid < 1 or not 0 < start <= peak <= _LIMITS["max_process_rss_bytes"]:
        raise ValueError("invalid historical process declaration")
    expected = {
        "start_bytes": start,
        "peak_bytes": peak,
        "sample_count": samples,
        "interval_seconds": _LIMITS["rss_interval_seconds"],
    }
    _same(memory, {"pid": pid, **expected}, "sampled RSS")
    return {
        "elapsed_seconds": elapsed,
        "worker_elapsed_seconds": child,
        "process_rss": {key: memory[key] for key in expected},
    }


def build_view(bodies: dict[str, _Row], plan: _Plan) -> _Row:
    """Bind both ordered pairs and expose only public process-level facts."""
    try:
        _admit(bodies, plan)
        rows: list[_Row] = []
        for index, (stage, attempt) in enumerate(_ATTEMPTS):
            pins = {
                f"{role}_sha256": plan[_path(stage, attempt, role)][1]
                for role in ("request", "audit", "result")
            }
            request = bodies[_path(stage, attempt, "request")]
            audit = bodies[_path(stage, attempt, "audit")]
            source_map = _bind(stage, request, audit, pins)
            if attempt == "repeat":
                if source_map != rows[-1]["source_map_sha256"]:
                    raise ValueError("repeat source map changed")
                prior = bodies[_path(stage, "original", "audit")]
                _same(audit["work"], prior["work"], "repeat seed work")
            rows.append(
                {
                    "stage": stage,
                    "attempt": attempt,
                    **pins,
                    "source_map_sha256": source_map,
                    "outer_selection_scored": False,
                    "final_released": stage == "scored",
                    "work": _work(audit),
                    "observed_updates": audit["observed_updates"],
                    **_process(audit, index),
                    "final_observation": None,
                }
            )
        linked = scoring_links(bodies, plan)
        if linked.keys() != {"original", "repeat"}:
            raise ValueError("incomplete scoring links")
        for row in rows[2:]:
            row["final_observation"] = linked[row["attempt"]]
        return {"schema_id": "p67-receipts-v1", "rows": rows}
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        OverflowError,
        RecursionError,
    ):
        raise ValueError("historical process receipt mismatch") from None
