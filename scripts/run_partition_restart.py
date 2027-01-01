"""Fixed serial oracle and same-process partition restart. No work at import."""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns
from typing import Any

import numpy as np

from src.adapters.partition_checkpoint_codec import (
    encode_partition,
    partition_frame_size,
    restore_partition,
)
from src.core.partitioned_recurrence import PartitionedRecurrence
from src.core.sparse_recurrence import SparseRecurrence, validate_recurrent_state
from src.shared.process_memory import ProcessRssSampler

TIERS = ((300, 1200, 81), (3000, 12000, 81))
OFFSETS = (0, 1, 7, 19)
WEIGHTS = (0.40, -0.15, 0.08, 0.05)
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
STEPS, SPLIT, PAIRS, OWNERS = 100, 53, 3, 3
WALL_NS, RSS, LIMIT = 30_000_000_000, 256 * 1024**2, 256 * 1024
Row = dict[str, Any]


class _Refused(RuntimeError):
    """Only controlled reasons from the harness may enter the bounded receipt."""


def _vectors(width):
    rng = np.random.default_rng(28)
    return rng.uniform(-0.2, 0.2, width), rng.uniform(-0.1, 0.1, (8, width))


def _inputs(width, edges, crossings, tier):
    destination = np.repeat(np.arange(width, dtype=np.int64), 4)
    source = (destination + np.tile(OFFSETS, width)) % width
    weights = np.tile(WEIGHTS, width)
    initial, drives = _vectors(width)

    # Independently enumerate the ring, using inverse floor cuts rather than searchsorted.
    def owner(unit):
        return ((unit + 1) * OWNERS - 1) // width

    remote = 0
    for i, (s, d, w) in enumerate(zip(source, destination, weights, strict=True)):
        dest, slot = divmod(i, 4)
        if d != dest or s != (dest + OFFSETS[slot]) % width or w != WEIGHTS[slot]:
            raise _Refused("unexpected edge order")
        remote += int(owner(int(s)) != owner(int(d)))
    if len(weights) != edges or remote != crossings:
        raise _Refused("unexpected graph totals")
    arrays = (source, destination, weights, initial, drives)
    binding = sha256()
    for array in arrays:
        binding.update(array.tobytes())
    tier.update(
        edges=len(weights),
        crossings=remote,
        inputs_sha256=binding.hexdigest(),
        input_bytes=[a.nbytes for a in arrays],
    )
    return arrays


class _Meter:
    def __init__(self, report, sampler):
        self.report = report
        self.sampler = sampler
        self.start = perf_counter_ns()

    def guard(self, *, sample=False):
        if sample:
            current = self.sampler.sample()
            if type(current) is not int or current <= 0:
                raise _Refused("RSS unavailable")
        memory = self.sampler.snapshot()
        self.report["elapsed_ns"] = perf_counter_ns() - self.start
        if not all(
            type(x) is int and x > 0
            for x in (memory.start_bytes, memory.peak_bytes, memory.sample_count)
        ):
            raise _Refused("invalid RSS observation")
        self.report["rss"] = asdict(memory)
        if not 0 < memory.start_bytes <= memory.peak_bytes <= RSS:
            raise _Refused("RSS limit")
        if not 0 <= self.report["elapsed_ns"] <= WALL_NS:
            raise _Refused("time limit")

    def measure(self, pair, name, call):
        self.report["phase"] = name
        self.guard()
        cost = pair["phases"].setdefault(name, dict(attempted=0, returned=0, ns=[]))
        cost["attempted"] += 1
        start = perf_counter_ns()
        try:
            result = call()
        finally:
            elapsed = perf_counter_ns() - start
            cost["ns"].append(elapsed)
        cost["returned"] += 1
        # Record returned bytes even on a limit crossed by that same call.
        if name == "capture_encode":
            pair["frame_bytes"] = len(result)
        elif name in ("source_checkpoint", "target_checkpoint"):
            pair[name + "_bytes"] = result.payload_bytes
        if elapsed <= 0:
            raise _Refused("invalid timer")
        self.guard(sample=True)
        return result


def _compare(pair, tick, actual, expected):
    validate_recurrent_state(actual, len(expected))
    differences = np.flatnonzero(actual.view(np.uint64) != expected.view(np.uint64))
    if differences.size:
        i = int(differences[0])
        pair["mismatch"] = dict(
            tick=tick, index=i, expected=float(expected[i]).hex(), actual=float(actual[i]).hex()
        )
        raise _Refused("state differs")
    pair["states_verified"] += 1


def _pair(meter, tier, arrays, repetition):
    width = tier["width"]
    source, destination, weights, initial, drives = arrays
    pair: Row = dict(
        repetition=repetition,
        phases={},
        states_verified=0,
        serial_projections=0,
        owner_projections=0,
    )
    tier["pairs"].append(pair)
    trace = np.empty((STEPS, width), dtype=np.float64)
    row = np.empty_like(initial)
    pair.update(
        trace_bytes=trace.nbytes,
        row_bytes=row.nbytes,
        runner_drive_bytes=drives.nbytes,
        runner_state_bytes=initial.nbytes,
    )
    serial = meter.measure(
        pair, "serial_setup", lambda: SparseRecurrence(width, source, destination, weights)
    )
    pair["serial_graph_bytes"] = serial.storage_bytes
    if serial.edges != tier["edges"] or serial.storage_bytes != 24 * tier["edges"]:
        raise _Refused("serial storage mismatch")

    state = initial

    def serial_tick():
        nonlocal state
        projected = serial.project(state)
        pair["serial_projections"] += 1
        state = np.tanh(projected + drives[tick % 8])
        validate_recurrent_state(state, width)
        trace[tick] = state

    for tick in range(STEPS):
        meter.measure(pair, "serial_tick", serial_tick)
    pair["trace_sha256"] = sha256(trace.data).hexdigest()

    def fresh():
        return PartitionedRecurrence(
            width, source, destination, weights, drives, initial, owners=OWNERS
        )

    def check_layout(runner, prefix):
        pair[prefix + "_graph_bytes"] = runner.graph_bytes
        pair[prefix + "_crossings"] = runner.remote_edges
        if runner.graph_bytes != serial.storage_bytes or runner.remote_edges != tier["crossings"]:
            raise _Refused("partition storage mismatch")

    def block(runner, start, stop, name):
        def advance():
            try:
                runner.advance()
            except Exception:
                # A failed tick exposes no per-owner progress. Keep the full possible cost.
                pair["unconfirmed_owner_projection_upper_bound"] = OWNERS
                raise
            pair["owner_projections"] += OWNERS
            current = runner.state
            validate_recurrent_state(current, width)
            row[:] = current

        for n in range(start, stop):
            meter.measure(pair, name, advance)
            if runner.next_tick != n + 1:
                raise _Refused("tick differs")
            _compare(pair, n + 1, row, trace[n])

    original = meter.measure(pair, "source_setup", fresh)
    check_layout(original, "source")
    if original.next_tick != 0 or original.state.tobytes() != initial.tobytes():
        raise _Refused("initial state differs")
    block(original, 0, SPLIT, "before_tick")
    chosen = meter.measure(pair, "source_checkpoint", original.checkpoint)
    pair.update(
        plan=chosen.plan.hex(), digest=chosen.digest.hex(), logical_bytes=chosen.payload_bytes
    )
    frame = meter.measure(pair, "capture_encode", lambda: encode_partition(original))
    pair["frame_sha256"] = sha256(frame).hexdigest()
    if (
        chosen.next_tick != SPLIT
        or chosen.payload_bytes != 72 + 12 * OWNERS + 8 * width
        or len(frame) != partition_frame_size(width, OWNERS)
        or len(frame) != chosen.payload_bytes + 10
    ):
        raise _Refused("unexpected generation")
    target = meter.measure(pair, "target_setup", fresh)
    check_layout(target, "target")
    plan = meter.measure(pair, "target_checkpoint", target.checkpoint).plan
    if plan != chosen.plan:
        raise _Refused("target plan differs")
    meter.measure(
        pair,
        "restore",
        lambda: restore_partition(
            target,
            frame,
            width=width,
            owners=OWNERS,
            expected_plan=plan,
            expected_tick=SPLIT,
            expected_digest=chosen.digest,
        ),
    )
    if target.next_tick != SPLIT:
        raise _Refused("restore tick differs")
    _compare(pair, SPLIT, target.state, trace[SPLIT - 1])
    block(target, SPLIT, STEPS, "after_tick")
    if pair["states_verified"] != STEPS + 1:
        raise _Refused("incomplete verification")
    reference = tier["pairs"][0]
    if any(
        pair[key] != reference[key] for key in ("plan", "digest", "frame_sha256", "trace_sha256")
    ):
        raise _Refused("nonrepeatable trajectory")
    meter.guard(sample=True)


def _summary(pair):
    def total(*names):
        return sum(sum(pair["phases"][name]["ns"]) for name in names)

    return dict(
        serial_steps_per_second=STEPS * 1e9 / total("serial_tick"),
        partition_steps_per_second=STEPS * 1e9 / total("before_tick", "after_tick"),
        cold_restart_ns=total("target_setup", "target_checkpoint", "restore"),
        save_ns=total("source_checkpoint", "capture_encode"),
    )


def _json(report):
    return (json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def _run() -> tuple[bytes, bool]:
    settings = {key: os.environ.get(key) == "1" for key in THREADS}
    report: Row = dict(
        protocol="partition_restart_first_tiers_v1",
        status="incomplete",
        phase="preflight",
        tier_limits=TIERS,
        python=platform.python_version(),
        numpy=np.__version__,
        thread_setting_is_one=settings,
        limits=dict(wall_ns=WALL_NS, sampled_rss=RSS, report_bytes=LIMIT),
        tiers=[],
        owners=OWNERS,
        pairs=PAIRS,
        steps=STEPS,
        split=SPLIT,
        offsets=OFFSETS,
        weights=WEIGHTS,
        seed=28,
        drive_rows=8,
    )
    sampler = ProcessRssSampler(interval_seconds=0.005)
    meter = _Meter(report, sampler)
    try:
        with sampler:
            meter.guard(sample=True)
            if not all(settings.values()):
                raise _Refused("thread preflight")
            for width, edges, crossings in TIERS:
                report["phase"] = "inputs"
                tier = dict(width=width, pairs=[])
                report["tiers"].append(tier)
                meter.guard(sample=True)
                arrays = _inputs(width, edges, crossings, tier)
                meter.guard(sample=True)
                for repetition in range(1, PAIRS + 1):
                    _pair(meter, tier, arrays, repetition)
                del arrays
            report["phase"] = "finalize"
            report["timings"] = [
                [_summary(pair) for pair in tier["pairs"]] for tier in report["tiers"]
            ]
            preview = _json(report)
            meter.guard(sample=True)
            if len(preview) > LIMIT:
                raise _Refused("final output limit")
            del preview
        meter.guard()
        report["status"] = "complete"
        data = _json(report)
        if len(data) > LIMIT:
            raise _Refused("final output limit")
        if perf_counter_ns() - meter.start > WALL_NS:
            raise _Refused("time limit")
        return data, True
    except Exception as error:
        report.update(
            status="incomplete",
            error=type(error).__name__,
            reason=str(error) if type(error) is _Refused else "phase failed",
        )
        report.pop("timings", None)
        report["elapsed_ns"] = perf_counter_ns() - meter.start
        try:
            meter.guard()
        except Exception:
            report["final_guard_failed"] = True
        data = _json(report)
        if len(data) > LIMIT:
            for tier in report["tiers"]:
                for pair in tier["pairs"]:
                    for cost in pair["phases"].values():
                        cost["total_ns"] = sum(cost.pop("ns"))
            report["samples_omitted"] = True
            data = _json(report)
        if len(data) > LIMIT:
            raise _Refused("incomplete receipt exceeds limit")
        return data, False


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    path = parser.parse_args(argv).output
    try:
        with path.open("xb") as output:
            data, complete = _run()
            if output.write(data) != len(data):
                raise OSError("short report write")
    except OSError as error:
        parser.error(str(error))
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
