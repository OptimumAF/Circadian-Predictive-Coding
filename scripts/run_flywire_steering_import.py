"""Import a pinned FlyWire steering subgraph and verify its numerical map."""

from argparse import ArgumentParser
from collections import Counter
from collections.abc import Callable
import csv
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from src.adapters import flywire_subgraph as fly
from src.core.coupled_energy import Array
from src.core.sparse_recurrence import SparseRecurrence
from src.shared.process_memory import ProcessRssSampler

IMPULSE = 720575940604737708
TICKS = 12
TOLERANCE = 1e-12
WALL = 90
RSS = 1536 * 1024**2
MAX_REPORT = 1024**2


def describe() -> dict[str, Any]:
    return dict(
        schema="flywire_v783_steering_subgraph_v1",
        connectivity=dict(
            version=fly.VERSION,
            doi="10.5281/zenodo.10676866",
            file="proofread_connections_783.feather",
            bytes=fly.CONNECTIVITY_BYTES,
            md5=fly.CONNECTIVITY_MD5,
            sha256=fly.CONNECTIVITY_SHA256,
            deposit_license="CC BY 4.0 (Zenodo record)",
            public_release_license="CC BY-NC 4.0 (FlyWire guidelines)",
        ),
        annotations=dict(
            version="v3.1.0",
            revision=fly.ANNOTATION_REVISION,
            sha256=fly.ANNOTATION_SHA256,
            doi="10.1038/s41586-024-07686-5",
            bytes=fly.ANNOTATION_BYTES,
        ),
        selected_ids=fly.DESCENDING,
        identity_reference="10.7554/eLife.102230",
        selected_annotation="cell_type == PFL3",
        probability_fields=fly.CHANNELS,
        optional_dependency=f"pyarrow=={fly.ARROW_VERSION}",
        impulse=IMPULSE,
        ticks=TICKS,
        atol=TOLERANCE,
        rtol=TOLERANCE,
        scale="0.5/max incoming aggregate count; 0 when no reported edges",
        limits=dict(
            max_units=fly.MAX_UNITS,
            input_bytes=1024**3,
            wall_seconds=WALL,
            sampled_rss_bytes=RSS,
            report_bytes=MAX_REPORT,
        ),
    )


def _simulate(
    units: dict[int, str], counts: Counter[tuple[int, int]], result: dict[str, Any]
) -> None:
    indices = {root: index for index, root in enumerate(units)}
    size = len(indices)
    pre = np.array([indices[source] for source, _ in counts], dtype=np.int64)
    post = np.array([indices[target] for _, target in counts], dtype=np.int64)
    values = np.fromiter(counts.values(), dtype=np.float64)
    dense = np.zeros((size, size), dtype=np.float64)
    dense[pre, post] = values
    maximum = float(dense.sum(axis=0).max())
    scale = 0.5 / maximum if maximum > 0.0 else 0.0
    dense *= scale
    sparse = SparseRecurrence(size, pre, post, values * scale)

    def dense_project(state: Array) -> Array:
        return state @ dense

    projects: dict[str, Callable[[Array], Array]] = dict(dense=dense_project, sparse=sparse.project)
    drive = np.zeros(size, dtype=np.float64)
    drive[indices[IMPULSE]] = 1.0
    arms: dict[str, Any] = {}
    result["simulation"] = dict(scale=scale, arms=arms)
    for name, project in projects.items():
        arm: dict[str, Any] = dict(projections_attempted=0, projections_returned=0)
        arms[name] = arm

        def measured(state: Array) -> Array:
            arm["projections_attempted"] += 1
            projected = project(state)
            if not np.isfinite(projected).all():
                raise ValueError("nonfinite FlyWire count projection")
            arm["projections_returned"] += 1
            return projected

        arm["basis"] = [measured(state).tolist() for state in np.eye(size)]
        state = np.zeros(size, dtype=np.float64)
        trace: list[list[float]] = []
        arm["trace"] = trace
        for tick in range(TICKS):
            state = np.tanh(measured(state) + (drive if tick == 0 else 0.0))
            trace.append(state.tolist())

    dense_outputs = np.array(arms["dense"]["basis"] + arms["dense"]["trace"])
    sparse_outputs = np.array(arms["sparse"]["basis"] + arms["sparse"]["trace"])
    result["simulation"]["maximum_absolute_error"] = float(
        np.max(np.abs(dense_outputs - sparse_outputs))
    )
    if not np.allclose(dense_outputs, sparse_outputs, atol=TOLERANCE, rtol=TOLERANCE):
        raise ValueError("dense and sparse FlyWire count projections diverged")


def run(annotations: Path, connections: Path) -> dict[str, Any]:
    work = dict(batch_attempts=0, batches_returned=0, rows_scanned=0, selected_region_rows=0)
    receipt: dict[str, Any] = {}
    result: dict[str, Any] = dict(
        protocol=describe(), status="incomplete", reason=None, work=work, inputs=receipt
    )
    sampler = ProcessRssSampler()
    began = perf_counter()
    try:
        with sampler:

            def guard() -> None:
                if perf_counter() - began > WALL or sampler.snapshot().peak_bytes > RSS:
                    raise ValueError("FlyWire import exceeded its time or sampled RSS budget")

            units = fly.load_units(annotations)
            result["selected_units"] = [
                dict(root_id=root, cell_type=name) for root, name in units.items()
            ]
            guard()
            regional = fly.load_connections(connections, units, work, receipt, guard)
            counts: Counter[tuple[int, int]] = Counter()
            result["reported_regions"] = []
            for row in regional:
                counts[row.source, row.destination] += row.synapses
                result["reported_regions"].append(
                    dict(
                        **asdict(row),
                        connection_evidence="reported_proofread_pair",
                        transmitter_evidence="predicted",
                        trainable=False,
                    )
                )
            result["aggregate_counts"] = [
                dict(source=pre, destination=post, synapses=count)
                for (pre, post), count in counts.items()
            ]
            result["unreported_pairs"] = [
                (pre, post) for pre in units for post in units if (pre, post) not in counts
            ]
            result["unreported_pair_evidence"] = "unknown"
            guard()
            _simulate(units, counts, result)
            sampler.sample()
            guard()
            result["status"] = "complete"
    except (csv.Error, OSError, ValueError, RuntimeError, FloatingPointError) as error:
        result["reason"] = f"{type(error).__name__}: {error}"
    finally:
        result["elapsed_seconds"] = perf_counter() - began
        try:
            result["process_rss"] = asdict(sampler.snapshot())
        except RuntimeError:
            result["process_rss"] = None
    return result


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--connections", type=Path)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args(argv)
    paths = (options.annotations, options.connections, options.output)
    if options.describe:
        if any(path is not None for path in paths):
            parser.error("--describe cannot be used with file arguments")
        print(json.dumps(describe(), indent=2, allow_nan=False))
        return 0
    if any(path is None for path in paths):
        parser.error("--annotations, --connections and --output are required")
    try:
        with options.output.open("xb") as output:
            result = run(options.annotations, options.connections)
            raw = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
            if len(raw) > MAX_REPORT:
                raise ValueError("FlyWire report exceeds one MiB")
            output.write(raw)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
