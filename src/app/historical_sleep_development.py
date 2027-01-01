"""Admit the archived P6.3 outer-development pair without reopening training or scoring."""

from __future__ import annotations

from datetime import datetime, timedelta
from hashlib import sha256
import json
import re
from typing import Any

from src.app import historical_sleep_preflight as train
from src.app.historical_sleep_scores import PUBLISHED, validate_scores

_Row = dict[str, Any]
_PROTOCOL = "continual_sleep_factor_outer_development_v1"
_METRIC = "phase6_two_task_accuracy_v1"
_RUNS = ("p63-sleep-factor-development", "p63-sleep-factor-development-repeat")
REFERENCE_SHA256 = train._RESULT[1]
_EVALUATIONS = 27 * 3
_EXAMPLES = 27 * (24 + 24 + 12)


def _path(run: str, kind: str) -> str:
    return f"{run}/sleep-factor-development.{kind}.json"


# Physical runs-relative paths from src/config/p612_findings_publication.json.
PINS: dict[str, tuple[int, str]] = {
    _path(_RUNS[0], "request"): (
        7764,
        "8bba0112aac729afb8ddc959b4be99a5bbdf0c706b93c4872471404f3ce4a553",
    ),
    _path(_RUNS[0], "result"): (
        58476,
        "e0795b279346054d9c4e4c680e3aea103e347e3dd49960c44b93f8b642eaa9b6",
    ),
    _path(_RUNS[0], "audit"): (
        735,
        "476a334e70a781d1d29aa95d889a6122dc80babe8419a5e440d40cb41c1a31bc",
    ),
    _path(_RUNS[1], "request"): (
        7764,
        "16b327f095d509f7fded69f5ced3526060f624af426776471a6911dc18ff397b",
    ),
    _path(_RUNS[1], "result"): (
        58476,
        "e0795b279346054d9c4e4c680e3aea103e347e3dd49960c44b93f8b642eaa9b6",
    ),
    _path(_RUNS[1], "audit"): (
        735,
        "e2a84acec8647de22c6a4eab19aeffa146b18358244a2e5f5f3fc08ce037584c",
    ),
}

# Frozen before scoring in docs/p63-sleep-factor-development.md.
_ADAPTER = "08dedd66328f41ab24403e29ca0f8bc8c4b10030528f9e4a2c745b4f0d330634"
_SOURCES = {
    **train._SOURCES,
    "src/app/continual_sleep_factor_development.py": "e6a498c107d0071b822309907691e225b1a1ae828c93f8435c94ba0cfa94bf88",
    "src/core/continual_metrics.py": "8eb491da4221a232a32a7cc1eb7b08a3c36a96fb748543450ac068dac3ae7f78",
    "scripts/run_p63_sleep_factor_preflight.py": train._ADAPTER,
}


def _result(result: _Row) -> None:
    facts = result["train_facts"]
    # Recreate the original write_exclusive bytes, distinct from compact manifest hashing.
    reference = json.dumps(facts, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if sha256(reference.encode("utf-8")).hexdigest() != REFERENCE_SHA256:
        raise ValueError("historical development training reference differs")
    train._result(facts)
    train._match(
        result,
        {
            "protocol_id": _PROTOCOL,
            "metric_contract_id": _METRIC,
            "reference_sha256": REFERENCE_SHA256,
            "train_facts": facts,
            "scored_seeds": result["scored_seeds"],
            "outer_selection_scored": True,
            "final_released": False,
        },
        "development scoring boundary",
    )
    validate_scores(result)


def _request(request: _Row, manifest: _Row) -> _Row:
    command = request.pop("command")
    if (
        not isinstance(command, list)
        or not isinstance(command[0], str)
        or not command[0].strip()
        or command[1:] != ["-m", "scripts.run_p63_sleep_factor_development", "--worker"]
    ):
        raise ValueError("historical sleep worker command differs")
    if datetime.fromisoformat(request["started_utc"]).utcoffset() != timedelta(0):
        raise ValueError("expected historical sleep UTC start")
    for key in ("python_version", "numpy_version"):
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", request[key]):
            raise ValueError("invalid historical sleep version")
    train._match(
        request,
        {
            "schema_id": "p63_sleep_factor_development_request_v1",
            "protocol_id": _PROTOCOL,
            "metric_contract_id": _METRIC,
            "reference_sha256": REFERENCE_SHA256,
            "planned_outer_evaluations": _EVALUATIONS,
            "planned_outer_examples": _EXAMPLES,
            "manifest": manifest,
            "manifest_sha256": sha256(train._canonical(manifest).encode()).hexdigest(),
            "source_sha256": _SOURCES,
            "adapter_sha256": _ADAPTER,
            "planned_optimizer_updates": train._UPDATES,
            "wall_limit_seconds": 120,
            "max_process_rss_bytes": train._RSS,
            "python_version": request["python_version"],
            "numpy_version": request["numpy_version"],
            "started_utc": request["started_utc"],
        },
        "request",
    )
    return request


def _audit(audit: _Row, run: str) -> None:
    rss = audit["process_rss"]
    if (
        rss.keys() != {"pid", "start_bytes", "peak_bytes", "sample_count", "interval_seconds"}
        or any(
            type(rss[key]) is not int
            for key in ("pid", "start_bytes", "peak_bytes", "sample_count")
        )
        or rss["pid"] <= 0
        or rss["sample_count"] < 2
        or not 0 < rss["start_bytes"] <= rss["peak_bytes"] <= train._RSS
        or rss["interval_seconds"] != 0.005
        or type(audit["elapsed_seconds"]) not in (int, float)
        or not 0 < audit["elapsed_seconds"] <= 120
    ):
        raise ValueError("historical sleep worker cost differs")
    train._match(
        audit,
        {
            "schema_id": "p63_sleep_factor_development_audit_v1",
            "status": "completed",
            "protocol_id": _PROTOCOL,
            "seed_count": 3,
            "cell_count": 27,
            "outer_evaluations": _EVALUATIONS,
            "outer_examples": _EXAMPLES,
            "reference_sha256": REFERENCE_SHA256,
            "planned_optimizer_updates": train._UPDATES,
            "process_rss": rss,
            "request_sha256": PINS[_path(run, "request")][1],
            "result_sha256": PINS[_path(run, "result")][1],
            "elapsed_seconds": audit["elapsed_seconds"],
        },
        "audit linkage",
    )


def build_view(bodies: dict[str, bytes]) -> dict[str, Any]:
    """Admit both triples together. Keep measured values and omit private commands."""
    if type(bodies) is not dict or bodies.keys() != PINS.keys():
        raise ValueError("expected both historical sleep triples")
    for path, (size, digest) in PINS.items():
        body = bodies[path]
        if type(body) is not bytes or len(body) != size or sha256(body).hexdigest() != digest:
            raise ValueError("historical sleep byte pin differs")
    original, repeat = (bodies[_path(run, "result")] for run in _RUNS)
    if original != repeat:
        raise ValueError("historical sleep results differ")
    try:
        result = train._parse(original)
        _result(result)
        requests = [
            _request(train._parse(bodies[_path(run, "request")]), result["train_facts"]["manifest"])
            for run in _RUNS
        ]
        audits = [train._parse(bodies[_path(run, "audit")]) for run in _RUNS]
        for run, audit in zip(_RUNS, audits, strict=True):
            _audit(audit, run)
        for key in ("python_version", "numpy_version"):
            train._match(requests[0][key], requests[1][key], key)
    except (AttributeError, IndexError, KeyError, OverflowError, RecursionError, TypeError) as exc:
        raise ValueError("malformed historical sleep record") from exc
    return {
        "result": result,
        "published": PUBLISHED.copy(),
        "requests": requests,
        "audits": audits,
        "pins": {path: {"bytes": size, "sha256": digest} for path, (size, digest) in PINS.items()},
        "scope": {
            "schema_id": "p63_sleep_factor_development_view_v1",
            "historical_outer_development": True,
            "byte_identical_repeat": True,
            "independent_replicates": False,
            "intervals_reported": False,
            "descriptive_sample_sd_published": True,
            "guard_role": "a_inner_guard",
            "limitations": "Descriptive development scores only. No causal, confirmation or release inference.",
        },
    }
