"""Write a complete toy comparison result as a local, JSON-safe artifact.

Inputs are a finished report and destination path. This adapter does not run
training or choose a comparison metric.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Mapping

from src.app.experiment_runner import ExperimentResult
from src.infra.local_result_json import (
    _write_payload,
    write_local_json_payload,
    write_local_result_json,
)
from src.infra.local_result_timing import ResultWriteTiming


def write_toy_result_json(
    result: ExperimentResult,
    path: str | Path,
    resolved_config: Mapping[str, object] | None = None,
    *,
    timing: ResultWriteTiming | None = None,
) -> None:
    """Write once after training and final scoring, refusing an existing path."""
    if resolved_config is None:
        if timing is None:
            write_local_result_json(result, path)
        else:
            write_local_result_json(result, path, timing=timing)
        return

    def convert() -> dict[str, object]:
        # Keep the original top-level keys and append the configuration last.
        payload = asdict(result)
        payload["resolved_config"] = dict(resolved_config)
        return payload

    if timing is None:
        write_local_json_payload(convert(), path)
        return
    with timing.observe() as measure:
        with measure("convert"):
            payload = convert()
        _write_payload(payload, path, measure)
