"""Verify one pinned C. elegans subgraph and its numerical recurrence."""

from argparse import ArgumentParser
from collections.abc import Callable
import csv
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from src.adapters import worm_chemical_connectome as worm
from src.core.coupled_energy import Array
from src.core.sparse_recurrence import SparseRecurrence
from src.shared.process_memory import ProcessRssSampler

TICKS = 12
TOLERANCE = 1e-12
WALL_SECONDS = 20
MAX_RSS = 256 * 1024**2
MAX_REPORT = 1024**2


def describe() -> dict[str, Any]:
    return dict(
        schema=worm.SCHEMA,
        source=dict(
            doi=worm.SOURCE_DOI,
            revision=worm.REVISION,
            url=worm.SOURCE_URL,
            sha256=worm.SOURCE_SHA256,
            dataset=worm.DATASET,
            source_file_license="no separate license declaration in source repository",
        ),
        units=worm.UNITS,
        recurrent_weight="0.5 * reported_count / maximum incoming count total",
        initial_drive=dict(AVBL=1.0, AVAR=-0.5),
        ticks=TICKS,
        atol=TOLERANCE,
        rtol=TOLERANCE,
        limits=dict(
            source_bytes=worm.MAX_SOURCE_BYTES,
            report_bytes=MAX_REPORT,
            elapsed_seconds=WALL_SECONDS,
            sampled_rss_bytes=MAX_RSS,
        ),
    )


def _simulate(graph: worm.ChemicalSubgraph, result: dict[str, Any]) -> None:
    unit_index = {unit: i for i, unit in enumerate(worm.UNITS)}
    source = np.array([unit_index[edge.source] for edge in graph.edges], dtype=np.int64)
    destination = np.array([unit_index[edge.destination] for edge in graph.edges], dtype=np.int64)
    counts = np.array([len(edge.synapse_ids) for edge in graph.edges], dtype=np.float64)
    n = len(worm.UNITS)
    dense = np.zeros((n, n), dtype=np.float64)
    dense[source, destination] = counts
    multiplier = 0.5 / float(dense.sum(axis=0).max())
    dense *= multiplier
    sparse = SparseRecurrence(n, source, destination, counts * multiplier)

    initial = np.zeros(n, dtype=np.float64)
    initial[unit_index["AVBL"]] = 1.0
    initial[unit_index["AVAR"]] = -0.5

    def dense_project(state: Array) -> Array:
        return state @ dense

    projections: dict[str, Callable[[Array], Array]] = dict(
        dense=dense_project, sparse=sparse.project
    )
    arms: dict[str, Any] = {}
    result["numerical_comparison"] = dict(multiplier=multiplier, arms=arms)
    for name, project in projections.items():
        receipt: dict[str, Any] = dict(projections_attempted=0, projections_returned=0)
        arms[name] = receipt

        def measured(state: Array) -> Array:
            receipt["projections_attempted"] += 1
            current = project(state)
            if not np.isfinite(current).all():
                raise ValueError("nonfinite subgraph projection")
            receipt["projections_returned"] += 1
            return current

        receipt["basis"] = [measured(state).tolist() for state in np.eye(n)]
        state = np.zeros(n, dtype=np.float64)
        trace: list[list[float]] = []
        receipt["trace"] = trace
        for tick in range(TICKS):
            drive = initial if tick == 0 else 0.0
            state = np.tanh(measured(state) + drive)
            trace.append(state.tolist())

    dense_values = np.array(arms["dense"]["basis"] + arms["dense"]["trace"])
    sparse_values = np.array(arms["sparse"]["basis"] + arms["sparse"]["trace"])
    result["numerical_comparison"]["maximum_absolute_error"] = float(
        np.max(np.abs(dense_values - sparse_values))
    )
    if not np.allclose(dense_values, sparse_values, rtol=TOLERANCE, atol=TOLERANCE):
        raise ValueError("sparse and dense subgraph results diverged")


def run(source: Path) -> dict[str, Any]:
    result: dict[str, Any] = dict(protocol=describe(), status="incomplete", reason=None)
    sampler = ProcessRssSampler()
    start = perf_counter()
    try:
        with sampler:
            graph = worm.load_subgraph(source)
            result["source_bytes"] = graph.source_bytes
            result["reported_edges"] = [
                dict(
                    **asdict(edge),
                    count=len(edge.synapse_ids),
                    evidence="reported_observation",
                    trainable=False,
                )
                for edge in graph.edges
            ]
            result["unreported_pairs"] = graph.unreported_pairs
            result["unreported_pair_evidence"] = "unknown"
            _simulate(graph, result)
            sampler.sample()
            if perf_counter() - start > WALL_SECONDS or sampler.snapshot().peak_bytes > MAX_RSS:
                raise ValueError("subgraph qualification budget exceeded")
            result["status"] = "complete"
    except (OSError, ValueError, RuntimeError, csv.Error) as error:
        result["reason"] = f"{type(error).__name__}: {error}"
    finally:
        result["elapsed_seconds"] = perf_counter() - start
        try:
            result["process_rss"] = asdict(sampler.snapshot())
        except RuntimeError:
            result["process_rss"] = None
    return result


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--describe", action="store_true")
    modes.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args(argv)
    if options.describe:
        if options.output:
            parser.error("--describe writes only to standard output")
        print(json.dumps(describe(), indent=2, allow_nan=False))
        return 0
    if not options.output:
        parser.error("--source requires --output")
    try:
        with options.output.open("xb") as output:
            result = run(options.source)
            raw = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
            if len(raw) > MAX_REPORT:
                raise ValueError("subgraph report exceeds one MiB")
            output.write(raw)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
