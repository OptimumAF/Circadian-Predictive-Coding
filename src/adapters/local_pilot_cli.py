"""CLI resource planning only; no model, dataset or execution dispatch.

Inputs are resource/context flags. Output is JSON and a success/refusal exit code.
Actual work accounting, experiment scoring and permissions belong to other ports.
"""

import argparse
from dataclasses import asdict
import json
from typing import Sequence

from src.core.local_pilot_budget import (
    FIRST_LOCAL_PILOT_LIMITS,
    LOCAL_PILOT_BUDGET_ID,
    PilotRequest,
    PilotResources,
    validate_local_pilot_request,
)
from src.core.local_pilot_comparison import compare_routing_plan

_RESOURCE_FLAGS = {
    "wall_seconds": float,
    "training_updates": int,
    "environment_steps": int,
    "cpu_threads": int,
    "process_memory_bytes": int,
    "replay_bytes": int,
    "model_download_bytes": int,
    "storage_bytes": int,
    "gpu_memory_bytes": int,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check a local simulated pilot's planned resources."
    )
    for name, converter in _RESOURCE_FLAGS.items():
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=converter,
            default=getattr(FIRST_LOCAL_PILOT_LIMITS, name),
        )
    parser.add_argument("--execution-target", default="local")
    parser.add_argument("--environment-kind", default="simulation")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--routing-comparison",
        action="append",
        metavar="JSON",
        help="Compare one simulated routing plan with a declared incumbent (aggregate estimates only).",
    )
    return parser


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate routing comparison field")
    return result


def _routing_plan(values: list[str]) -> object:
    if len(values) != 1 or len(values[0]) > 2048 or not values[0].isascii():
        raise ValueError("supply one routing comparison of at most 2048 ASCII bytes")
    try:
        return json.loads(values[0], object_pairs_hook=_unique_fields)
    except (json.JSONDecodeError, RecursionError) as error:
        raise ValueError("invalid routing comparison JSON") from error


def run_preflight(arguments: Sequence[str] | None = None) -> int:
    parsed = build_parser().parse_args(arguments)
    try:
        resources = PilotResources(**{name: getattr(parsed, name) for name in _RESOURCE_FLAGS})
        request = validate_local_pilot_request(
            PilotRequest(resources, parsed.execution_target, parsed.environment_kind, parsed.device)
        )
        result = {
            "status": "accepted",
            "scope": "resource_preflight_only",
            "budget_id": LOCAL_PILOT_BUDGET_ID,
            "request": asdict(request),
            "limits": asdict(FIRST_LOCAL_PILOT_LIMITS),
        }
        if parsed.routing_comparison is not None:
            result["routing_comparison"] = compare_routing_plan(
                request, _routing_plan(parsed.routing_comparison)
            )
    except ValueError as error:
        print(
            json.dumps(
                {"status": "rejected", "budget_id": LOCAL_PILOT_BUDGET_ID, "error": str(error)}
            )
        )
        return 2
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0


def main() -> None:
    raise SystemExit(run_preflight())
