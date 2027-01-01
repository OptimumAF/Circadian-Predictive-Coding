"""Prepare a bounded full/compact generation handoff. See docs/compact-handoff.md.

The import and declaration paths construct no inputs, runners or samplers.
One output invocation spends a separately admitted observation on entry.
"""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
from time import get_clock_info, perf_counter_ns
from typing import Any

TIERS = ((300, 1200, 81), (3000, 12000, 81))
OFFSETS = (0, 1, 7, 19)
WEIGHTS = (0.40, -0.15, 0.08, 0.05)
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
STEPS, SPLIT, OWNERS = 64, 29, 3
WALL_NS, RSS, LIMIT = 30_000_000_000, 256 * 1024**2, 256 * 1024
Row = dict[str, Any]


DIRECTIONS = (("full", "compact"), ("compact", "full"))
TIER_CALLS = dict(
    inputs=1,
    serial_setup=1,
    trace_setup=1,
    serial_tick=64,
    serial_trace=64,
    frame_compare=1,
)
ARM_CALLS = dict(
    source_setup=1,
    source_read=1,
    source_compare=1,
    before_tick=29,
    before_read=29,
    before_compare=29,
    source_checkpoint=1,
    capture_encode=1,
    target_setup=1,
    target_read=1,
    target_compare=1,
    target_checkpoint=1,
    restore=1,
    restored_read=1,
    restored_compare=1,
    restored_checkpoint=1,
    after_tick=35,
    after_read=35,
    after_compare=35,
    fallback_checkpoint=1,
)


def describe() -> Row:
    """Publish the fixed matrix and aggregate work bounds without allocating a graph."""
    return dict(
        protocol="compact_handoff_v1",
        tier_limits=TIERS,
        directions=DIRECTIONS,
        steps=STEPS,
        split=SPLIT,
        continuation=STEPS - SPLIT,
        resume_drive=SPLIT % 8,
        owners=OWNERS,
        seed=28,
        drive_rows=8,
        offsets=OFFSETS,
        weights=WEIGHTS,
        limits=dict(wall_ns=WALL_NS, sampled_rss=RSS, report_bytes=LIMIT),
        tier_calls=TIER_CALLS,
        arm_calls=ARM_CALLS,
        caps=dict(
            calls=1088,
            graphs=2,
            serial_setups=2,
            partition_setups=8,
            serial_ticks=128,
            serial_traces=128,
            partition_ticks=256,
            owner_projections=768,
            state_reads=268,
            state_compares=268,
            checkpoints=16,
            encodes=4,
            restores=4,
            frame_compares=2,
        ),
    )


class _Refused(RuntimeError):
    """A bounded refusal whose phase is safe to publish."""


def _require(valid, reason):
    if not valid:
        raise _Refused(reason)


class _Meter:
    """Take a receipt before calling each operation and retain failed call costs."""

    def __init__(self, report, sampler):
        self.report = report
        self.sampler = sampler
        self.start = perf_counter_ns()

    def guard(self):
        sample = self.sampler.sample()
        rss = self.sampler.snapshot()
        elapsed = perf_counter_ns() - self.start
        self.report["elapsed_ns"] = elapsed
        self.report["rss"] = asdict(rss)
        if not all(
            type(x) is int and x > 0
            for x in (sample, rss.start_bytes, rss.peak_bytes, rss.sample_count)
        ):
            raise _Refused("invalid RSS observation")
        _require(rss.start_bytes <= rss.peak_bytes <= RSS, "RSS limit")
        _require(0 <= elapsed <= WALL_NS, "time limit")

    def call(self, scope, phase, operation, *args, **kwargs):
        self.report["phase"] = phase
        self.guard()
        limits = ARM_CALLS if "source" in scope else TIER_CALLS
        cost = scope["costs"].setdefault(phase, dict(attempted=0, returned=0, ns=[]))
        if cost["attempted"] >= limits[phase]:
            raise _Refused("phase limit")
        cost["attempted"] += 1
        start = perf_counter_ns()
        try:
            value = operation(*args, **kwargs)
        finally:
            elapsed = perf_counter_ns() - start
            cost["ns"].append(elapsed)
        cost["returned"] += 1
        # Payloads are already owed if a completed call crosses the next guard.
        if phase.endswith("_checkpoint"):
            scope[phase + "_bytes"] = value.payload_bytes
        elif phase == "capture_encode":
            scope["frame_bytes"] = len(value)
        elif phase == "trace_setup":
            scope["trace_bytes"] = value.nbytes
        if elapsed < 0:
            raise _Refused("invalid clock")
        self.guard()
        return value


def _inputs(width, edges, crossings, tier):
    import numpy as np

    destination = np.repeat(np.arange(width, dtype=np.int64), 4)
    source = (destination + np.tile(OFFSETS, width)) % width
    weights = np.tile(WEIGHTS, width)
    rng = np.random.default_rng(28)
    initial = rng.uniform(-0.2, 0.2, width)
    drives = rng.uniform(-0.1, 0.1, (8, width))

    # Independent inverse of the runner's floor cuts, including boundary units.
    def owner(unit):
        return ((unit + 1) * OWNERS - 1) // width

    remote = 0
    for i, (s, d, w) in enumerate(zip(source, destination, weights, strict=True)):
        dest, slot = divmod(i, 4)
        if d != dest or s != (dest + OFFSETS[slot]) % width or w != WEIGHTS[slot]:
            raise _Refused("edge order")
        remote += int(owner(int(s)) != owner(int(d)))
    arrays = (source, destination, weights, initial, drives)
    digest = sha256()
    for array in arrays:
        array.setflags(write=False)
        digest.update(array.data)
    sizes = [array.nbytes for array in arrays]
    tier.update(
        edges=len(weights), crossings=remote, input_bytes=sizes, inputs_sha256=digest.hexdigest()
    )
    _require(len(weights) == edges and remote == crossings, "graph totals")
    _require(sizes == [width * k for k in (32, 32, 32, 8, 64)], "input payload")
    return arrays


def _serial(meter, tier, arrays):
    import numpy as np

    from src.core.sparse_recurrence import SparseRecurrence, validate_recurrent_state

    s, d, weights, state, drives = arrays
    width = tier["width"]
    graph = meter.call(tier, "serial_setup", SparseRecurrence, width, s, d, weights)
    tier.update(serial_graph_bytes=graph.storage_bytes, serial_edges=graph.edges)
    _require(
        graph.edges == tier["edges"] and graph.storage_bytes == 24 * graph.edges, "serial graph"
    )
    trace = meter.call(tier, "trace_setup", np.empty, (STEPS, width), dtype=np.float64)
    _require(trace.nbytes == STEPS * tier["state_bytes"], "trace payload")

    def advance(old, drive):
        projections = tier["serial_projections"]
        with np.errstate(over="raise", invalid="raise"):
            projections["attempted"] += 1
            value = graph.project(old)
            projections["returned"] += 1
            successor = np.tanh(value + drive)
        validate_recurrent_state(successor, width)
        return successor

    for tick in range(STEPS):
        state = meter.call(tier, "serial_tick", advance, state, drives[tick % 8])
        meter.call(tier, "serial_trace", np.copyto, trace[tick], state)
    trace.setflags(write=False)
    tier["trace_sha256"] = sha256(trace.data).hexdigest()
    return trace


def _layout(tier, runner, backend):
    width = tier["width"]
    layout = dict(
        backend=runner.backend,
        graph_bytes=runner.graph_bytes,
        crossings=runner.remote_edges,
        edge_counts=runner.owner_edge_counts,
        output_widths=runner.owner_output_widths,
        drive_bytes=64 * width,
        state_bytes=8 * width,
    )
    _require(
        runner.backend == backend
        and runner.graph_bytes == tier["serial_graph_bytes"]
        and runner.remote_edges == tier["crossings"]
        and runner.owner_edge_counts == (tier["edges"] // OWNERS,) * OWNERS
        and runner.owner_output_widths
        == (width if backend == "full" else width // OWNERS,) * OWNERS,
        "runner layout",
    )
    return layout


def _arm(meter, tier, arrays, trace, direction, prior_frame):
    from src.adapters.partition_checkpoint_codec import (
        encode_partition,
        partition_frame_size,
        restore_partition,
    )
    from src.core.partitioned_recurrence import PartitionedRecurrence
    from src.core.sparse_recurrence import validate_recurrent_state

    width = tier["width"]
    sources, destinations, weights, initial, drives = arrays
    source, target = direction
    arm: Row = dict(source=source, target=target, costs={}, verified_states=0)
    tier["arms"].append(arm)
    stream = sha256()

    def fresh(role, backend):
        runner = meter.call(
            arm,
            role + "_setup",
            PartitionedRecurrence,
            width,
            sources,
            destinations,
            weights,
            drives=drives,
            initial=initial,
            owners=OWNERS,
            backend=backend,
        )
        arm[role + "_layout"] = _layout(tier, runner, backend)
        return runner

    def inspect(runner, prefix, tick, expected, *, append=False):
        state = meter.call(arm, prefix + "_read", lambda: runner.state)

        def compare():
            _require(runner.next_tick == tick, "drive phase differs")
            validate_recurrent_state(state, width)
            # Match all 64 bits, including the sign of each zero.
            if state.tobytes() != expected.tobytes():
                for i, (actual, reference) in enumerate(zip(state, expected, strict=True)):
                    if actual.tobytes() != reference.tobytes():
                        arm["mismatch"] = dict(
                            tick=tick,
                            index=i,
                            expected=float(reference).hex(),
                            actual=float(actual).hex(),
                        )
                        break
                raise _Refused("state differs")
            arm["verified_states"] += 1

        meter.call(arm, prefix + "_compare", compare)
        if append:
            stream.update(state.data)

    def advance(runner, prefix, start, end):
        for tick in range(start, end):
            meter.call(arm, prefix + "_tick", runner.advance)
            inspect(runner, prefix, tick + 1, trace[tick], append=True)

    original = fresh("source", source)
    inspect(original, "source", 0, initial)
    advance(original, "before", 0, SPLIT)
    chosen = meter.call(arm, "source_checkpoint", original.checkpoint)
    arm.update(
        plan=chosen.plan.hex(),
        digest=chosen.digest.hex(),
        logical_bytes=chosen.payload_bytes,
        tick=chosen.next_tick,
    )
    _require(
        chosen.next_tick == SPLIT and chosen.payload_bytes == 72 + 12 * OWNERS + 8 * width,
        "source generation",
    )
    frame = meter.call(arm, "capture_encode", encode_partition, original)
    arm["frame_sha256"] = sha256(frame).hexdigest()
    _require(
        len(frame) == partition_frame_size(width, OWNERS) == chosen.payload_bytes + 10,
        "frame size",
    )
    if prior_frame is not None:
        tier["frames_equal"] = meter.call(tier, "frame_compare", bytes.__eq__, prior_frame, frame)
        _require(tier["frames_equal"] is True, "frame differs")
        first = tier["arms"][0]
        _require(
            all(arm[k] == first[k] for k in ("tick", "plan", "digest", "frame_sha256")),
            "generation differs",
        )

    replacement = fresh("target", target)
    inspect(replacement, "target", 0, initial)
    cold = meter.call(arm, "target_checkpoint", replacement.checkpoint)
    _require(cold.next_tick == 0 and cold.plan == chosen.plan, "target plan differs")
    # Take binding from the receiving configuration and generation from the
    # independently retained source, never from the frame's own header.
    meter.call(
        arm,
        "restore",
        restore_partition,
        replacement,
        frame,
        width=width,
        owners=OWNERS,
        expected_plan=cold.plan,
        expected_tick=chosen.next_tick,
        expected_digest=chosen.digest,
    )
    arm["resumed_at"] = replacement.next_tick
    inspect(replacement, "restored", SPLIT, trace[SPLIT - 1])
    installed = meter.call(arm, "restored_checkpoint", replacement.checkpoint)
    arm["restored_equal"] = installed == chosen
    _require(arm["restored_equal"] is True, "restored shards differ")
    advance(replacement, "after", SPLIT, STEPS)
    arm["final_tick"] = replacement.next_tick
    fallback = meter.call(arm, "fallback_checkpoint", original.checkpoint)
    arm.update(
        fallback_tick=original.next_tick,
        fallback_equal=fallback == chosen,
        trace_sha256=stream.hexdigest(),
    )
    _require(arm["fallback_tick"] == SPLIT and arm["fallback_equal"] is True, "fallback changed")
    _require(
        arm["verified_states"] == STEPS + 3 and arm["trace_sha256"] == tier["trace_sha256"],
        "trajectory differs",
    )
    return frame


def _tier(meter, width, edges, crossings):
    tier: Row = dict(
        width=width,
        costs={},
        arms=[],
        serial_projections=dict(attempted=0, returned=0),
        state_bytes=width * 8,
    )
    meter.report["results"].append(tier)
    arrays = meter.call(tier, "inputs", _inputs, width, edges, crossings, tier)
    trace = _serial(meter, tier, arrays)
    prior = None
    for direction in DIRECTIONS:
        prior = _arm(meter, tier, arrays, trace, direction, prior)
    meter.guard()


def _charges(report):
    """A thrown advance exposes no inner progress. Keep the full possible charge."""
    for tier in report["results"]:
        for scope in (tier, *tier["arms"]):
            scope["elapsed_calls_ns"] = 0
            for cost in scope["costs"].values():
                samples = cost["ns"]
                cost.update(
                    total_ns=sum(samples),
                    first_ns=samples[0] if samples else None,
                    zero_count=samples.count(0),
                )
                scope["elapsed_calls_ns"] += cost["total_ns"]
        for arm in tier["arms"]:

            def count(phase, field):
                return arm["costs"].get(phase, {}).get(field, 0)

            for key, scale in (
                ("owner_projections", lambda _: OWNERS),
                ("slot_counts", lambda name: tier["width"] * (OWNERS if name == "full" else 1)),
            ):
                arm[key] = {
                    label: sum(
                        count(phase, field) * scale(arm[role])
                        for phase, role in (("before_tick", "source"), ("after_tick", "target"))
                    )
                    for label, field in (
                        ("attempted_upper_bound", "attempted"),
                        ("confirmed", "returned"),
                    )
                }
            arm["state_read_bytes"] = {
                field: tier["state_bytes"]
                * sum(count(phase, field) for phase in ARM_CALLS if phase.endswith("_read"))
                for field in ("attempted", "returned")
            }
            arm["logical_crossing_bytes"] = {
                field: 8
                * tier["crossings"]
                * (count("before_tick", field) + count("after_tick", field))
                for field in ("attempted", "returned")
            }


def _complete(scope, expected):
    costs = scope["costs"]
    _require(list(costs) == list(expected), "unexpected phase order")
    for name, cap in expected.items():
        cost = costs[name]
        _require(
            cost["attempted"] == cost["returned"] == len(cost["ns"]) == cap,
            "incomplete phase work",
        )


def _summary(tier):
    _complete(tier, TIER_CALLS)
    _require(
        tier["serial_projections"] == dict(attempted=STEPS, returned=STEPS)
        and tier["frames_equal"] is True
        and len(tier["arms"]) == 2,
        "incomplete tier",
    )
    serial = tier["costs"]["serial_tick"]["total_ns"]
    _require(serial > 0, "unresolved serial time")
    result: Row = dict(
        width=tier["width"],
        elapsed_calls_ns=tier["elapsed_calls_ns"],
        serial_tick_ns=serial,
        serial_ticks_per_second=STEPS * 1e9 / serial,
        arms=[],
        backend_tick_ns=dict(full=0, compact=0),
    )
    for arm in tier["arms"]:
        _complete(arm, ARM_CALLS)
        costs = arm["costs"]
        before = costs["before_tick"]["total_ns"]
        after = costs["after_tick"]["total_ns"]
        _require(min(before, after) > 0, "unresolved direction time")
        result["elapsed_calls_ns"] += arm["elapsed_calls_ns"]
        result["backend_tick_ns"][arm["source"]] += before
        result["backend_tick_ns"][arm["target"]] += after
        result["arms"].append(
            dict(
                source=arm["source"],
                target=arm["target"],
                before_tick_ns=before,
                after_tick_ns=after,
                before_ticks_per_second=SPLIT * 1e9 / before,
                after_ticks_per_second=(STEPS - SPLIT) * 1e9 / after,
                save_ns=costs["source_checkpoint"]["total_ns"]
                + costs["capture_encode"]["total_ns"],
                cold_restart_ns=sum(
                    costs[name]["total_ns"]
                    for name in ("target_setup", "target_checkpoint", "restore")
                ),
            )
        )
    result["backend_ticks_per_second"] = {
        name: STEPS * 1e9 / duration for name, duration in result["backend_tick_ns"].items()
    }
    return result


def _preflight(report, np):
    report.update(
        python=platform.python_version(),
        numpy=np.__version__,
        system=platform.system(),
        machine=platform.machine(),
        byteorder=sys.byteorder,
        clock=vars(get_clock_info("perf_counter")),
        thread_limit_one={key: os.environ.get(key) == "1" for key in THREADS},
    )
    _require(
        report["python"] == "3.11.0"
        and report["numpy"] == "2.4.6"
        and report["system"] == "Windows"
        and report["machine"] == "AMD64"
        and report["byteorder"] == "little",
        "environment preflight",
    )
    _require(all(report["thread_limit_one"].values()), "thread preflight")
    clock = report["clock"]
    _require(
        clock["monotonic"] is True
        and clock["adjustable"] is False
        and clock["implementation"] == "QueryPerformanceCounter()"
        and clock["resolution"] == 1e-7,
        "clock preflight",
    )


def _encode(report):
    return (json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def _run() -> tuple[bytes, bool]:
    report: Row = dict(**describe(), status="incomplete", phase="preflight", results=[])
    meter = None
    try:
        import numpy as np
        from src.shared.process_memory import ProcessRssSampler

        sampler = ProcessRssSampler(interval_seconds=0.005)
        meter = _Meter(report, sampler)
        with sampler:
            meter.guard()
            _preflight(report, np)
            for spec in TIERS:
                _tier(meter, *spec)
            report["phase"] = "finalize"
            _charges(report)
            report["timings"] = [_summary(row) for row in report["results"]]
            report["status"] = "complete"
            _require(len(_encode(report)) <= LIMIT, "output limit")
            meter.guard()
        meter.guard()
        _require(
            sum(row["elapsed_calls_ns"] for row in report["timings"]) <= report["elapsed_ns"],
            "unaccountable time",
        )
        data = _encode(report)
        _require(len(data) <= LIMIT, "final output limit")
        _require(
            report["elapsed_ns"] <= perf_counter_ns() - meter.start <= WALL_NS, "final clock limit"
        )
        return data, True
    except Exception as error:
        report.update(
            status="incomplete",
            error=type(error).__name__,
            reason=str(error) if type(error) is _Refused else "phase failed",
        )
        report.pop("timings", None)
        _charges(report)
        if meter is not None:
            try:
                meter.guard()
            except Exception:
                report["final_guard_failed"] = True
        data = _encode(report)
        if len(data) > LIMIT:
            for tier in report["results"]:
                for scope in (tier, *tier["arms"]):
                    for cost in scope["costs"].values():
                        cost.pop("ns", None)
            report["samples_omitted"] = True
            data = _encode(report)
        _require(len(data) <= LIMIT, "incomplete receipt exceeds limit")
        return data, False


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.describe:
        print(json.dumps(describe(), allow_nan=False, indent=2))
        return 0
    try:
        with args.output.open("xb") as stream:
            data, complete = _run()
            if stream.write(data) != len(data):
                raise OSError("short report write")
    except OSError as error:
        parser.error(str(error))
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
