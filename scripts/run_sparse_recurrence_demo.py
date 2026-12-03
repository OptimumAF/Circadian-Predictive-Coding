"""Run the first two fixed sparse versus dense recurrent scaling tiers."""

from argparse import ArgumentParser
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
from time import perf_counter, perf_counter_ns
from typing import Any

import numpy as np

from src.core.coupled_energy import Array
from src.core.sparse_recurrence import Index, SparseRecurrence, validate_recurrent_state
from src.shared.process_memory import ProcessRssSampler

TIERS = (300, 3000)
OFFSETS = (0, 1, 7, 19)
WEIGHTS = (0.40, -0.15, 0.08, 0.05)
STEPS = 100
REPEATS = 3
DRIVE_COUNT = 8
SEED = 28
TOL = 1e-12
WALL = 30
RSS = 256 * 1024**2


def describe() -> dict[str, Any]:
    return dict(
        protocol_id="sparse_recurrence_first_tiers_v1",
        units=TIERS,
        source_offsets=OFFSETS,
        edge_weights=WEIGHTS,
        recurrence="tanh(state @ matrix + drive): edges from source to destination",
        random_seed=SEED,
        drive_vectors=DRIVE_COUNT,
        steps_per_repeat=STEPS,
        paired_repeats=REPEATS,
        tolerance=dict(relative=TOL, absolute=TOL),
        host_limits=dict(wall_seconds=WALL, sampled_peak_rss_bytes=RSS, report_bytes=1024**2),
        timing="whole trajectory including checks, tanh and writes to preallocated state trace",
        scope="float64 recurrence engineering; no training or task score",
    )


def _ring(width: int) -> tuple[Index, Index, Array]:
    destination = np.repeat(np.arange(width, dtype=np.int64), len(OFFSETS))
    source = (destination + np.tile(OFFSETS, width)) % width
    return source, destination, np.tile(WEIGHTS, width)


def _dense_project(state: Array, matrix: Array) -> Array:
    validate_recurrent_state(state, matrix.shape[0])
    result = state @ matrix
    if not np.isfinite(result).all():
        raise ValueError("dense recurrent projection exceeded finite float64")
    return result


def _repeat(
    project: Callable[[Array], Array],
    start: Array,
    drives: Array,
    trace: Array,
    work: dict[str, int],
) -> int:
    state = start
    began = perf_counter_ns()
    for tick in range(len(trace)):
        work["steps_attempted"] += 1
        state = np.tanh(project(state) + drives[tick % len(drives)])
        trace[tick] = state
        work["steps_returned"] += 1
    return perf_counter_ns() - began


def run_demo() -> dict[str, Any]:
    report: dict[str, Any] = dict(protocol=describe(), status="incomplete", reason=None, tiers=[])
    sampler = ProcessRssSampler()
    began = perf_counter()
    try:
        with sampler:

            def guard() -> None:
                if perf_counter() - began > WALL or sampler.snapshot().peak_bytes > RSS:
                    raise ValueError("sparse recurrence benchmark budget exhausted")

            for width in TIERS:
                guard()
                source, destination, weights = _ring(width)
                sparse = SparseRecurrence(width, source, destination, weights)
                dense = np.zeros((width, width), dtype=np.float64)
                dense[source, destination] = weights
                rng = np.random.default_rng(SEED)
                start = rng.uniform(-0.2, 0.2, width)
                drives = rng.uniform(-0.1, 0.1, (DRIVE_COUNT, width))
                traces = {
                    name: np.empty((STEPS, width), dtype=np.float64) for name in ("sparse", "dense")
                }
                work = {name: dict(steps_attempted=0, steps_returned=0) for name in traces}
                tier: dict[str, Any] = dict(
                    units=width,
                    edges=sparse.edges,
                    storage_bytes=dict(sparse=sparse.storage_bytes, dense=dense.nbytes),
                    explicit_benchmark_arrays=dict(
                        source_edges=source.nbytes + destination.nbytes + weights.nbytes,
                        start_and_drive=start.nbytes + drives.nbytes,
                        trajectory_buffers=sum(value.nbytes for value in traces.values()),
                        one_sparse_weighted_edge_vector=weights.nbytes,
                    ),
                    attempts=work,
                    pairs=[],
                )
                report["tiers"].append(tier)
                sampler.sample()
                for index in range(REPEATS):
                    guard()
                    pair: dict[str, Any] = dict(repetition=index + 1, times_ns={})
                    tier["pairs"].append(pair)
                    order = ("sparse", "dense") if index % 2 == 0 else ("dense", "sparse")
                    pair["order"] = order
                    for name in order:
                        call = (
                            sparse.project
                            if name == "sparse"
                            else partial(_dense_project, matrix=dense)
                        )
                        pair["times_ns"][name] = _repeat(
                            call, start, drives, traces[name], work[name]
                        )
                        del call
                        guard()
                    pair["maximum_absolute_error"] = float(
                        np.max(np.abs(traces["sparse"] - traces["dense"]))
                    )
                    pair["matches"] = bool(
                        np.allclose(traces["sparse"], traces["dense"], atol=TOL, rtol=TOL)
                    )
                    if not pair["matches"]:
                        raise ValueError("sparse and dense recurrent trajectories diverged")
                # Why: release the paired tier buffers before constructing the next tier.
                del sparse, dense, traces, source, destination, weights, start, drives
            sampler.sample()
            guard()
            report["status"] = "complete"
    except (RuntimeError, ValueError, FloatingPointError) as error:
        report["reason"] = f"{type(error).__name__}: {error}"
    finally:
        report["elapsed_seconds"] = perf_counter() - began
        try:
            report["process_rss"] = asdict(sampler.snapshot())
        except RuntimeError:
            report["process_rss"] = None
    return report


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true")
    mode.add_argument("--output", type=Path)
    options = parser.parse_args(argv)
    if options.describe:
        print(json.dumps(describe(), indent=2, allow_nan=False))
        return 0
    try:
        with options.output.open("x", encoding="utf-8") as output:
            report = run_demo()
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
    except OSError as error:
        parser.error(str(error))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
