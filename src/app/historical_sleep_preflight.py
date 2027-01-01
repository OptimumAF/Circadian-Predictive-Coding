"""Verify and project the historical P6.3 preflight in memory, without study imports."""

from __future__ import annotations

from datetime import datetime, timedelta
from hashlib import sha256
import json
import re
from typing import Any

from src.app.historical_sleep_cells import ARMS, SEEDS, validate_cells

_Row = dict[str, Any]
_PROTOCOL = "continual_sleep_factor_train_only_v1"
_RSS = 256 * 1024 * 1024
_UPDATES = 648
_RUNS = ("p63-sleep-factor-preflight", "p63-sleep-factor-preflight-repeat")
_RESULT = (45189, "e3140d5a0529dc3023b90b60801d8f9caf2e15dd8edb4a85fa875f76f60d624d")


def _path(run: str, kind: str) -> str:
    return f"{run}/sleep-factor-preflight.{kind}.json"


# Relative to runs, transcribed from src/config/p612_findings_publication.json.
PINS: dict[str, tuple[int, str]] = {
    _path(_RUNS[0], "request"): (
        7139,
        "2edce528fbb161439959fe695fc918dc859febb48a39bce99305248dfe39a2d2",
    ),
    _path(_RUNS[0], "result"): _RESULT,
    _path(_RUNS[0], "audit"): (
        616,
        "2892e7fb4585f4e253235a3be88af4f12513b63d7adfbb8ecc3fcee38d44e610",
    ),
    _path(_RUNS[1], "request"): (
        7139,
        "949f9a6a474484b832d584afc016ee0dc3d9aa595b02bbbb1966180077d7b227",
    ),
    _path(_RUNS[1], "result"): _RESULT,
    _path(_RUNS[1], "audit"): (
        616,
        "7592848822b87bffb80ceee4528246f8818a8663f574892432b1f77784cb4b7f",
    ),
}

# Frozen producer declaration, not hashes of the current checkout.
_ADAPTER = "dae68cbdb8ef0464ff9a4971bfaedc2e50dc4d75980693a236a5a92eb38d0d3c"
_SOURCES = {
    "src/app/continual_sleep_factor_preflight.py": "f5b7d8d8f071ecd7c429f87581e52033b3a99e754721b7dd01635241f75bb6ff",
    "src/app/continual_trigger_replay_schedule.py": "e4e1316fb94beff2c005dfca0acaad3e729cc9174be0fac9a9a0ede0219ab042",
    "src/app/continual_arrived_benchmark.py": "21b8d25f7174cf16187054bca6bd41f6ed17dbede2284eb61efd69f16b275ae7",
    "src/app/continual_shift_benchmark.py": "53037d6cfbf4a24a807eb5a4b67d5525cc422e1d209e39ab5c54c1ec0018f5fa",
    "src/app/numpy_sleep_decisions.py": "085aa77b010dee217bea6467119addc3c3cca14437b669d350d404f00e5950b0",
    "src/app/sleep_schedule.py": "23cbde1e0f3c60bf35fd143e3e7ee63955862818c0b686c4ecb5eadb5a46b5c9",
    "src/core/backprop_mlp.py": "bb961b86a5034869356ed1f4a2e609a8b6c1d087e80c8e87b1ec26b07f17b85b",
    "src/core/predictive_coding.py": "681eae4c48c52b4b0731d859f9947c224ff2c48f4a7ac0d593b1d4b758eeed46",
    "src/core/circadian_predictive_coding.py": "08f36db0a5c1f71d5de198fe0cf1c1be0e6a37eaf5855dec53bbb4a299ec27aa",
    "src/core/sleep_telemetry.py": "b63c33b379254a5423831de68b7ec40cbc46d7ad8c96ef2ac6bc9fd1ea058a7d",
    "src/infra/continual_roles.py": "b3ea9afd00586a7e5aa2343a73f8f3ee245fa72d4162bb806f5439c86c904dd1",
    "src/infra/datasets.py": "b3ca4e1939afdcced4b22404daaec41303f71f4d3461c797b75f63cbfece747e",
    "src/shared/process_memory.py": "78662728047b0a6fdd8b29fd0e54a1c09dbbac9d90e6d8c9dfbb5225bc6e8f10",
}


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _match(actual: object, expected: object, section: str) -> None:
    # Match JSON types too: false and 0 cannot substitute for each other.
    if _canonical(actual) != _canonical(expected):
        raise ValueError(f"historical sleep {section} differs")


def _unique(pairs: list[tuple[str, Any]]) -> _Row:
    row = dict(pairs)
    if len(row) != len(pairs):
        raise ValueError("duplicate historical sleep key")
    return row


def _parse(body: bytes) -> _Row:
    row = json.loads(body.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(row, dict):
        raise ValueError("expected historical sleep object")
    _canonical(row)  # Reject nonfinite values, including exponent overflow.
    return row


def _result(result: _Row) -> None:
    manifest = result["manifest"]
    source = manifest["source"]
    training = source["training"]
    _match(
        manifest,
        {
            "source": {
                "training": training,
                "inner_guard_fraction": 0.2,
                "outer_selection_fraction": 0.2,
                "guard_drop_tolerance": 0.0,
                "protocol_id": "continual_arrived_roles_v6",
            },
            "seeds": SEEDS,
            "confirmation_seeds": [151, 157, 163, 167, 173, 179, 181, 191, 193, 197],
            "arms": ARMS,
            "width": 8,
            "planned_width": 12,
            "epochs_per_phase": 12,
            "guard_drop_tolerance": 0.0,
            "max_optimizer_updates": 700,
            "max_process_rss_bytes": _RSS,
            "protocol_id": _PROTOCOL,
        },
        "manifest",
    )
    for key in (
        "hidden_dim",
        "phase_a_epochs",
        "phase_b_epochs",
        "circadian_sleep_interval_phase_a",
        "circadian_sleep_interval_phase_b",
    ):
        _match(training[key], 8 if key == "hidden_dim" else 12, key)
    _match(
        result,
        {
            "protocol_id": _PROTOCOL,
            "manifest": manifest,
            "seed_results": result["seed_results"],
            "final_released": False,
            "outer_selection_scored": False,
        },
        "result boundary",
    )
    validate_cells(result)


def _request(request: _Row, manifest: _Row) -> _Row:
    command = request.pop("command")
    if (
        not isinstance(command, list)
        or not isinstance(command[0], str)
        or not command[0].strip()
        or command[1:] != ["-m", "scripts.run_p63_sleep_factor_preflight", "--worker"]
    ):
        raise ValueError("historical sleep worker command differs")
    if datetime.fromisoformat(request["started_utc"]).utcoffset() != timedelta(0):
        raise ValueError("expected historical sleep UTC start")
    for key in ("python_version", "numpy_version"):
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", request[key]):
            raise ValueError("invalid historical sleep version")
    _match(
        request,
        {
            "schema_id": "p63_sleep_factor_preflight_request_v1",
            "manifest": manifest,
            "manifest_sha256": sha256(_canonical(manifest).encode()).hexdigest(),
            "source_sha256": _SOURCES,
            "adapter_sha256": _ADAPTER,
            "planned_optimizer_updates": _UPDATES,
            "wall_limit_seconds": 120,
            "max_process_rss_bytes": _RSS,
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
        or not 0 < rss["start_bytes"] <= rss["peak_bytes"] <= _RSS
        or rss["interval_seconds"] != 0.005
        or type(audit["elapsed_seconds"]) not in (int, float)
        or not 0 < audit["elapsed_seconds"] <= 120
    ):
        raise ValueError("historical sleep worker cost differs")
    _match(
        audit,
        {
            "schema_id": "p63_sleep_factor_preflight_audit_v1",
            "status": "completed",
            "protocol_id": _PROTOCOL,
            "seed_count": 3,
            "cell_count": 27,
            "guarded_sleep_attempts": 15,
            "planned_optimizer_updates": _UPDATES,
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
        result = _parse(original)
        _result(result)
        requests = [
            _request(_parse(bodies[_path(run, "request")]), result["manifest"]) for run in _RUNS
        ]
        audits = [_parse(bodies[_path(run, "audit")]) for run in _RUNS]
        for run, audit in zip(_RUNS, audits, strict=True):
            _audit(audit, run)
        for key in ("python_version", "numpy_version"):
            _match(requests[0][key], requests[1][key], key)
    except (AttributeError, IndexError, KeyError, OverflowError, RecursionError, TypeError) as exc:
        raise ValueError("malformed historical sleep record") from exc
    return {
        "result": result,
        "requests": requests,
        "audits": audits,
        "pins": {path: {"bytes": size, "sha256": digest} for path, (size, digest) in PINS.items()},
        "scope": {
            "schema_id": "p63_sleep_factor_preflight_view_v1",
            "historical_train_only": True,
            "byte_identical_repeat": True,
            "independent_replicates": False,
            "uncertainty_reported": False,
            "guard_role": "a_inner_guard",
            "limitations": "Feasibility only. No causal, downstream accuracy or release inference.",
        },
    }
