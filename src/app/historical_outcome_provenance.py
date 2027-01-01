"""Bind the P6.10b2 receipts and prove removal of one LF-delimited provenance member."""

from __future__ import annotations

from datetime import datetime, timedelta
from hashlib import sha256
import json
from typing import Any

from src.app.historical_outcome_lines import locate

_Row = dict[str, Any]
_Pins = dict[str, tuple[int, str]]
DELTA = 178_970
_PURE = "p610-outcome-cost-pure"
_V2 = "p610-outcome-costs-v2"
_ROLES = {
    "result": "outcome-costs.result.json",
    "markdown": "outcome-costs.md",
    "request": "outcome-costs.request.json",
    "audit": "outcome-costs.audit.json",
}
_SCOPE = "source_bound_unchanged_complete_official_report_reader_and_all_original_outcomes_against_scoped_costs"
# docs/p610-outcome-cost-presentation.md, frozen 127-file v2 map and three pure inputs.
_SOURCE = "0fdd3bc110b47e560a4c5429886c5db2792cf917490febe4c6e13bd63810d069"
_INPUTS = {
    "report": (7537678, "363ed97dba808281d13224526b4b36614ae452188cade256992b530b6ab03088"),
    "inventory": (15490091, "46b923ad046a2c980f60a6d2d6fc16f9415c7cfe1787893c2078c2263091821f"),
    "retention": (17804510, "3338c308a36425a82716e831bd276c46f6d2a2936d27afaec4930c239d04b970"),
}


def _wire(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("ascii")


def _small(raw: bytes) -> _Row:
    if len(raw) > 512 * 1024:
        raise ValueError("oversized publication metadata")
    value = json.loads(raw.decode("ascii"))
    if type(value) is not dict or _wire(value) != raw:
        raise ValueError("noncanonical historical receipt")
    return value


def _same(value: object, expected: object) -> None:
    if _wire(value) != _wire(expected):
        raise ValueError("saved outcome declaration differs")


def _id(pin: tuple[int, str]) -> _Row:
    return {"byte_count": pin[0], "sha256": pin[1]}


def _ids(pins: _Pins, directory: str) -> _Row:
    return {
        role: _id(pins[f"{directory}/{leaf}"])
        for role, leaf in _ROLES.items()
        if directory.startswith(_V2) or role in ("result", "markdown")
    }


def _check_request(request: _Row, pure: _Row, directory: str) -> None:
    sources = request["source_sha256"]
    compact = json.dumps(sources, sort_keys=True, separators=(",", ":")).encode("ascii")
    command = request["command"]
    stamp = datetime.fromisoformat(request["started_utc"])
    if (
        type(sources) is not dict
        or len(sources) != 127
        or sha256(compact).hexdigest() != _SOURCE
        or stamp.utcoffset() != timedelta(0)
        or type(command) is not list
        or len(command) != 6
        or any(type(arg) is not str or not arg for arg in command)
        or command[1:-1] != ["-m", "scripts.run_p610_outcome_costs", "--publish", "--output-dir"]
        or command[-1].replace("\\", "/").split("/")[-1] != directory
    ):
        raise ValueError("saved publication request differs")
    expected = {
        "schema_id": "p610_outcome_costs_request_v1",
        "protocol_id": "p610_complete_original_outcome_cost_publication_v1",
        "source_map_sha256": _SOURCE,
        "scope": {
            "cells": 560,
            "contexts": 60,
            "checkpoints": 1680,
            "cell_metrics": 3360,
            "metric_vectors": 626,
            "primary_statements": 116,
            "complete_report_readers": 1,
        },
        "validation_budget_seconds": 240,
        "new_measurement_training_or_final_access_authorized": False,
        "original_P6_10_acceptance_complete": False,
    }
    retained = {"inputs", "source_sha256", "started_utc", "command", "environment"}
    _same({k: v for k, v in request.items() if k not in retained}, expected)
    environment = request["environment"]
    if environment.keys() != {"python_version", "numpy_version", "platform", "processor"} or any(
        type(value) is not str for value in environment.values()
    ):
        raise ValueError("outcome process declaration differs")
    inputs = request["inputs"]
    if inputs.keys() != {
        "report_files",
        "inventory_files",
        "retention_files",
        "current_upstream_requests",
        "prior_handoffs",
        "pure_files",
        "whole_input_identities",
        "scope_identity",
    }:
        raise ValueError("outcome input declaration differs")
    _same(
        inputs["pure_files"],
        [{"directory": "artifacts/runs/" + _PURE + s, "files": pure} for s in ("", "-repeat")],
    )
    _same(inputs["whole_input_identities"], {k: _id(pin) for k, pin in _INPUTS.items()})
    upstream = inputs["current_upstream_requests"]
    if upstream.keys() != {k + s for k in _INPUTS for s in ("", "-repeat")}:
        raise ValueError("missing original request bindings")
    _same(inputs["scope_identity"], upstream["report"]["scope_identity"])
    for kind, pin in _INPUTS.items():
        original, repeat = inputs[kind + "_files"]
        for bundle, suffix in ((original, ""), (repeat, "-repeat")):
            files = bundle["files"]
            _same(files["result"], _id(pin))
            if files.keys() != _ROLES.keys():
                raise ValueError("original file set differs")
            _same(upstream[kind + suffix]["inputs"], upstream[kind]["inputs"])


def _strip(raw: bytes, pure: _Row, successor: bytes) -> tuple[int, bytes]:
    # The known two-space writer puts the next sorted key at depth one.
    # Feed both surviving spans to SHA-256 without copying the full result.
    marker = b'\n  "provenance": '
    start = raw.index(marker) + 1
    stop = start + DELTA
    if (
        raw.count(marker) != 1
        or not raw.startswith(b"  },\n" + successor, stop - 5)
        or len(raw) - DELTA != pure["byte_count"]
    ):
        raise ValueError("unexpected provenance address")
    view = memoryview(raw)
    digest = sha256(view[:start])
    digest.update(view[stop:])
    if digest.hexdigest() != pure["sha256"]:
        raise ValueError("pure publication identity differs")
    return start, raw[start:stop]


def _views(result: bytes, markdown: bytes, pure: _Row) -> tuple[bytes, _Row]:
    if not result.startswith(b"{\n") or not result.endswith(b"}\n"):
        raise ValueError("unexpected historical result framing")
    _, member = _strip(result, pure["result"], b'  "rows": ')
    begin = b"## Coverage, original contracts and provenance\n\n```json\n"
    end = b"```\n\n## Original whole process segments\n"
    start = markdown.index(begin) + len(begin)
    stop = markdown.index(end, start)
    offset, inserted = _strip(markdown, pure["markdown"], b'  "schema_id": ')
    if member != inserted or not start < offset < offset + DELTA < stop:
        raise ValueError("publication provenance members differ")
    meta = _small(markdown[start:stop])
    if meta["new_measurement_training_or_final_access"] is not False:
        raise ValueError("derivation scope differs")
    return markdown[:offset] + markdown[offset + DELTA :], meta


def _bind(request: _Row, audit: _Row, meta: _Row, files: _Row) -> None:
    inputs = request["inputs"]
    report = inputs["report_files"][0]["files"]
    shared = {
        "inputs": inputs,
        "source_map_sha256": request["source_map_sha256"],
        "complete_original_report_parts": {k: report[k] for k in ("request", "result", "audit")},
        "complete_original_report_readers": 1,
        "new_measurement_training_or_final_access": False,
    }
    _same(meta["input_identities"], inputs["whole_input_identities"])
    _same(
        meta["provenance"],
        {
            **shared,
            "validation_scope": "current_" + _SCOPE,
            "source_sha256": request["source_sha256"],
        },
    )
    elapsed = audit["derivative_validation_elapsed_seconds"]
    if (
        type(elapsed) not in (float, int)
        or not 0 <= elapsed < 240
        or meta["original_P6_10_acceptance_complete"] is not False
    ):
        raise ValueError("derivative validation or authority diverged")
    _same(
        audit,
        {
            **shared,
            "schema_id": "p610_outcome_costs_audit_v1",
            "status": "completed",
            "protocol_id": request["protocol_id"],
            "request_identity": files["request"],
            "files": {key: files[key] for key in ("result", "markdown")},
            "coverage": meta["coverage"],
            "stage_storage_totals": meta["stage_storage_totals"],
            "derivative_validation_elapsed_seconds": elapsed,
            "validation_scope": "one_current_" + _SCOPE.replace("complete", "whole"),
            "original_P6_10_acceptance_complete": False,
        },
    )


def _bound_rows(pins: _Pins, bodies: dict[str, bytes]) -> list[_Row]:
    names: set[str] = set()
    retained: set[str] = set()
    for directory in (_PURE, _V2):
        for suffix in ("", "-repeat"):
            ids = _ids(pins, directory + suffix)
            for role in ids:
                path = directory + suffix + "/" + _ROLES[role]
                names.add(path)
                if directory == _V2 and (not suffix or role in ("request", "audit")):
                    retained.add(path)
    if pins.keys() != names or bodies.keys() != retained:
        raise ValueError("outcome file set differs")
    for name, raw in bodies.items():
        if type(raw) is not bytes or (len(raw), sha256(raw).hexdigest()) != pins[name]:
            raise ValueError("retained outcome bytes differ")
    pure = _ids(pins, _PURE)
    _same(_ids(pins, _PURE + "-repeat"), pure)
    outputs = _ids(pins, _V2)
    repeated = _ids(pins, _V2 + "-repeat")
    for role in pure:
        _same(repeated[role], outputs[role])
    result = bodies[_V2 + "/" + _ROLES["result"]]
    markdown = bodies[_V2 + "/" + _ROLES["markdown"]]
    original, meta = _views(result, markdown, pure)
    previous = b""
    started = ""
    for directory in (_V2, _V2 + "-repeat"):
        request = _small(bodies[directory + "/" + _ROLES["request"]])
        audit = _small(bodies[directory + "/" + _ROLES["audit"]])
        files = _ids(pins, directory)
        _check_request(request, pure, directory)
        _bind(request, audit, meta, files)
        stamp = request.pop("started_utc")
        output = request["command"][-1].replace("\\", "/")
        request["command"] = [*request["command"][:-1], output.rpartition("/")[0]]
        if previous and (started == stamp or _wire(request) != previous):
            raise ValueError("v2 request declaration drift")
        started = stamp
        previous = _wire(request)
    return locate(original, markdown)


def build_rows(pins: _Pins, bodies: dict[str, bytes]) -> list[_Row]:
    """Verify both paired derivatives before exposing either set of physical addresses."""
    try:
        return _bound_rows(pins, bodies)
    except (LookupError, TypeError, AttributeError, ValueError, RecursionError, OverflowError):
        raise ValueError("historical outcome bindings differ") from None
