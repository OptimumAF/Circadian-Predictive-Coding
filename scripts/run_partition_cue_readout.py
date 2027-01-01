"""Describe or record a fixed TRAIN-only delayed first-action readout on two CPU tiers.

See docs/partition-cue-readout.md for the prospective admission boundary.
No closed-loop rollout, dense comparison, restart or automatic execution.
"""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
from time import get_clock_info, perf_counter_ns
from typing import Any

import numpy as np

from src.core.line_navigation import LineNavigation
from src.core.partitioned_recurrence import PartitionedRecurrence
from src.core.sparse_recurrence import SparseRecurrence, validate_recurrent_state
from src.shared.process_memory import ProcessRssSampler

TIERS = ((300, 1200, 81), (3000, 12000, 81))
OFFSETS = (0, 1, 7, 19)
WEIGHTS = (0.40, -0.15, 0.08, 0.05)
OWNERS, SEED, RIDGE = 3, 28, 0.01
TRAIN = tuple((0, delay, goal) for delay in (1, 2, 3) for goal in (-2, 2))
DEV = tuple((x, d, g) for x in (-1, 1) for d in (4, 6) for g in (-2, 2))
FITTED = ("serial", "partition", "memoryless")
METHODS = (*FITTED, "zero", "cue_bit")
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
WALL_NS, RSS, LIMIT = 30_000_000_000, 256 * 1024**2, 256 * 1024
Row = dict[str, Any]


class _Refused(RuntimeError):
    """Safe reason for ending one chargeable attempt."""


def describe() -> Row:
    """Return the complete, non-selectable matrix without constructing inputs."""
    return dict(
        protocol="partition_cue_first_action_v1",
        tiers=TIERS,
        train=TRAIN,
        development=DEV,
        methods=METHODS,
        owners=OWNERS,
        offsets=OFFSETS,
        weights=WEIGHTS,
        seed=SEED,
        timing="perf_counter_ns raw deltas, zero means unresolved, positive tick sums required",
        penalty=RIDGE,
        tie_action=0,
        setup_scope="56 public runner setups, including the internal work of 28 partition setups",
        graph_constructions=dict(serial=28, partition_global_validation=28, owner_graphs=84),
        cue_bit_scope="ideal retained instruction, timed float conversion only, no latch writes",
        crossing_scope="logical float64 reads, zero network transport",
        trace_scope="serial trace copy and partition state readback timed separately from ticks",
        train_ticks=sum(1 + delay for _, delay, _ in TRAIN),
        development_ticks=sum(1 + delay for _, delay, _ in DEV),
        caps=dict(
            constructions=56,
            ticks=264,
            serial_projections=132,
            owner_projections=396,
            solves=6,
            train_predictions=36,
            development_predictions=80,
            first_steps=80,
        ),
        limits=dict(wall_ns=WALL_NS, sampled_rss=RSS, report_bytes=LIMIT),
        inputs=dict(
            initial="zero",
            first="position/2, cue sign, zero",
            later="position/2, zero, zero",
            encoding="tanh each value, fixed two sign rows for position and cue",
        ),
        readout="six centered terminal states / sqrt(width), dual ridge with free intercept",
        decision="right iff strictly positive, left otherwise",
        per_tier_calls=dict(
            graph=1,
            drives=14,
            serial_setup=14,
            partition_setup=14,
            serial_tick=66,
            serial_trace=66,
            partition_tick=66,
            partition_read=66,
            compare=66,
            memoryless_features=14,
            step=40,
            **{method + "_fit": 1 for method in FITTED},
            **{method + "_train_score": 6 for method in FITTED},
            **{method + "_development_score": 8 for method in METHODS},
        ),
        threads=THREADS,
        scope="one first action after passive delay, fixed serial then three sequential owners",
    )


class _Meter:
    """Charge calls before entry, keeping even a thrown or over-budget phase."""

    def __init__(self, report, sampler):
        self.report = report
        self.sampler = sampler
        self.start = perf_counter_ns()

    def guard(self):
        current = self.sampler.sample()
        rss = self.sampler.snapshot()
        self.report["elapsed_ns"] = perf_counter_ns() - self.start
        self.report["rss"] = asdict(rss)
        if not all(
            type(x) is int and x > 0
            for x in (current, rss.start_bytes, rss.peak_bytes, rss.sample_count)
        ):
            raise _Refused("RSS unavailable")
        if not 0 < rss.start_bytes <= rss.peak_bytes <= RSS:
            raise _Refused("RSS limit")
        if not 0 <= self.report["elapsed_ns"] <= WALL_NS:
            raise _Refused("time limit")

    def solve(self, gram, labels):
        """One inner solve per head. Its time belongs to the enclosing fit."""
        work = self.report["results"][-1]["solves"]
        if work["attempted"] >= len(FITTED):
            raise _Refused("solve cap")
        work["attempted"] += 1
        result = np.linalg.solve(gram, labels)
        work["returned"] += 1
        if result.shape != (6,) or not np.isfinite(result).all():
            raise _Refused("nonfinite solve")
        return result

    def call(self, name, function, *args):
        self.report["phase"] = name
        self.guard()
        tier = self.report["results"][-1]
        cost = tier["costs"].setdefault(name, dict(attempted=0, returned=0, ns=[]))
        if cost["attempted"] >= self.report["per_tier_calls"][name]:
            raise _Refused("work cap")
        cost["attempted"] += 1
        start = perf_counter_ns()
        try:
            result = function(*args)
        finally:
            elapsed = perf_counter_ns() - start
            cost["ns"].append(elapsed)
        cost["returned"] += 1
        if elapsed < 0:
            raise _Refused("invalid clock")
        self.guard()
        return result


def _signs(width):
    return np.random.default_rng(SEED).choice([-1.0, 1.0], size=(2, width))


def _graph(width):
    dest = np.repeat(np.arange(width, dtype=np.int64), len(OFFSETS))
    src = (dest + np.tile(np.array(OFFSETS, dtype=np.int64), width)) % width
    weights = np.tile(WEIGHTS, width)
    return src, dest, weights, _signs(width)


def _drives(signs, start, delay, cue):
    """No goal, action or requested backend enters this encoder."""
    if not 1 <= delay < 8 or cue not in (-1, 1):
        raise ValueError("invalid public prefix")
    position = np.tanh(start / 2) * signs[0]
    drives = np.tile(position, (delay + 1, 1))
    drives[0] += np.tanh(float(cue)) * signs[1]
    return drives


def _serial_tick(graph, state, drive):
    with np.errstate(over="raise", invalid="raise"):
        successor = np.tanh(graph.project(state) + drive)
    validate_recurrent_state(successor, len(state))
    return successor


def _memoryless(drive):
    return np.tanh(drive)


def _compare(tick, actual, reference, runner):
    validate_recurrent_state(actual, len(reference))
    if runner.next_tick != tick or actual.tobytes() != reference.tobytes():
        raise _Refused("state or phase differs")


def _features(meter, tier, arrays, start, delay, cue):
    width = tier["width"]
    src, dst, weights, signs = arrays
    drives = meter.call("drives", _drives, signs, start, delay, cue)
    initial = np.zeros(width, dtype=np.float64)
    trace = np.empty_like(drives)
    episode = dict(
        public_prefix=(start / 2, cue, delay),
        tick_count=len(drives),
        drive_bytes=drives.nbytes,
        partition_drive_copy_bytes=drives.nbytes,
        trace_bytes=trace.nbytes,
        drive_sha256=sha256(drives.data).hexdigest(),
        verified=0,
    )
    tier["episodes"].append(episode)
    serial = meter.call("serial_setup", SparseRecurrence, width, src, dst, weights)
    if (
        type(serial) is not SparseRecurrence
        or serial.edges != tier["edges"]
        or serial.storage_bytes != tier["graph_bytes"]
    ):
        raise _Refused("serial graph mismatch")
    state = initial
    for tick, drive in enumerate(drives):
        state = meter.call("serial_tick", _serial_tick, serial, state, drive)
        meter.call("serial_trace", np.copyto, trace[tick], state)
    episode["trace_sha256"] = sha256(trace.data).hexdigest()
    runner = meter.call(
        "partition_setup",
        lambda: PartitionedRecurrence(width, src, dst, weights, drives, initial, owners=OWNERS),
    )
    if (
        type(runner) is not PartitionedRecurrence
        or runner.graph_bytes != serial.storage_bytes
        or runner.remote_edges != tier["crossings"]
    ):
        raise _Refused("partition graph mismatch")
    for tick, expected in enumerate(trace, start=1):
        meter.call("partition_tick", runner.advance)
        actual = meter.call("partition_read", lambda: runner.state)
        meter.call("compare", _compare, tick, actual, expected, runner)
        episode["verified"] += 1
        tier["verified_ticks"] += 1
    return dict(
        serial=state,
        partition=actual,
        memoryless=meter.call("memoryless_features", _memoryless, drives[-1]),
    )


def _fit(rows, labels, solve):
    """Six observations, so solve in sample space even at the widest tier."""
    if len(rows) != 6 or labels.shape != (6,):
        raise _Refused("training shape")
    x = np.stack(rows) / math.sqrt(len(rows[0]))
    center = x.mean(axis=0)
    centered = x - center
    gram = centered @ centered.T + RIDGE * np.eye(6)
    alpha = solve(gram, labels - labels.mean())
    weights = centered.T @ alpha
    head = np.append(weights, labels.mean() - center @ weights)
    if head.shape != (x.shape[1] + 1,) or not np.isfinite(head).all():
        raise _Refused("invalid head")
    head.setflags(write=False)
    return head


def _score(head, features):
    return float((features / math.sqrt(len(features))) @ head[:-1] + head[-1])


def _action(score):
    if not math.isfinite(score):
        raise _Refused("nonfinite score")
    return int(score > 0.0)


def _train(meter, tier, arrays):
    rows = [_features(meter, tier, arrays, start, delay, goal // 2) for start, delay, goal in TRAIN]
    labels = np.array([goal // 2 for _, _, goal in TRAIN], dtype=np.float64)
    heads = {}
    for name in FITTED:
        features = [row[name] for row in rows]
        head = meter.call(name + "_fit", _fit, features, labels, meter.solve)
        heads[name] = head
        scores = [meter.call(name + "_train_score", _score, head, x) for x in features]
        if not all(math.isfinite(x) for x in scores):
            raise _Refused("nonfinite train score")
        with np.errstate(over="raise", invalid="raise"):
            loss = float(np.mean((np.array(scores) - labels) ** 2))
        if not math.isfinite(loss):
            raise _Refused("nonfinite training error")
        tier["methods"][name].update(
            train_scores=scores,
            train_mse=loss,
            head_sha256=sha256(head.data).hexdigest(),
            head_bytes=head.nbytes,
            train_feature_bytes=sum(x.nbytes for x in features),
            gram_bytes=6 * 6 * 8,
        )
    serial_scores = tier["methods"]["serial"]["train_scores"]
    partition_scores = tier["methods"]["partition"]["train_scores"]
    if any(a.hex() != b.hex() for a, b in zip(serial_scores, partition_scores, strict=True)):
        raise _Refused("train score differs")
    if heads["serial"].tobytes() != heads["partition"].tobytes():
        raise _Refused("head differs")
    return heads


def _step(start, goal, action):
    environment = LineNavigation(start, goal)
    moved = environment.step(action)
    position = moved.observation[0]
    expected = (start + 2 * action - 1) / 2
    if (
        position != expected
        or moved.terminal != (expected == goal / 2)
        or moved.reward != float(moved.terminal)
    ):
        raise _Refused("unexpected first step")
    return dict(position=position, terminal=moved.terminal, reward=moved.reward)


def _develop(meter, tier, arrays, heads):
    for case in DEV:
        start, delay, goal = case
        # Capture only the public tick-zero bit for the ideal memory control.
        cue = goal // 2
        rows = _features(meter, tier, arrays, start, delay, cue)
        scores = {
            name: meter.call(name + "_development_score", _score, heads[name], rows[name])
            for name in FITTED
        }
        scores["zero"] = meter.call("zero_development_score", float, 0)
        scores["cue_bit"] = meter.call("cue_bit_development_score", float, cue)
        if scores["serial"].hex() != scores["partition"].hex():
            raise _Refused("decision differs")
        actions = {name: _action(score) for name, score in scores.items()}
        for name, score in scores.items():
            action = actions[name]
            move = meter.call("step", _step, start, goal, action)
            tier["methods"][name]["decisions"].append(
                dict(
                    case=case,
                    score=score,
                    action=action,
                    correct=action == int(goal > 0),
                    margin=score * (goal // 2),
                    **move,
                )
            )
    for arm in tier["methods"].values():
        decisions = arm["decisions"]
        arm["correct"] = sum(item["correct"] for item in decisions)
        arm["both_correct"] = sum(
            a["correct"] and b["correct"]
            for a, b in zip(decisions[::2], decisions[1::2], strict=True)
        )
        arm["accuracy"] = arm["correct"] / len(DEV)
    last_only = tier["methods"]["memoryless"]["decisions"]
    if any(
        a["score"].hex() != b["score"].hex()
        for a, b in zip(last_only[::2], last_only[1::2], strict=True)
    ):
        raise _Refused("memoryless control depends on earlier cue")
    if (
        any(tier["methods"][m]["correct"] != 4 for m in ("memoryless", "zero"))
        or tier["methods"]["cue_bit"]["correct"] != 8
    ):
        raise _Refused("control inconsistency")


def _tier(meter, width, edges, crossings):
    tier: Row = dict(
        width=width,
        edges=edges,
        crossings=crossings,
        phase_counts={},
        costs={},
        verified_ticks=0,
        solves=dict(attempted=0, returned=0),
        episodes=[],
        methods={name: dict(decisions=[]) for name in METHODS},
    )
    meter.report["results"].append(tier)
    arrays = meter.call("graph", _graph, width)
    s, d, w, signs = arrays
    tier["graph_bytes"] = s.nbytes + d.nbytes + w.nbytes
    tier["cut_values_per_tick"] = crossings
    tier["network_bytes"] = 0
    tier["encoder_bytes"] = signs.nbytes
    tier["state_bytes"] = 8 * width
    tier["projections_per_complete_tick"] = dict(serial=1, partition=OWNERS)
    tier["inputs_sha256"] = sha256(b"".join(array.tobytes() for array in arrays)).hexdigest()
    if len(s) != edges or tier["graph_bytes"] != 24 * edges or signs.shape != (2, width):
        raise _Refused("graph layout")
    if any(len(cases) > cap for cases, cap in ((TRAIN, 6), (DEV, 8))):
        raise _Refused("case limit")
    tier["split"] = "train"
    heads = _train(meter, tier, arrays)
    tier["phase_counts"]["train"] = tier["verified_ticks"]
    tier["split"] = "development"
    _develop(meter, tier, arrays, heads)
    tier["phase_counts"]["development"] = tier["verified_ticks"] - tier["phase_counts"]["train"]
    if tier["phase_counts"] != {"train": 18, "development": 48}:
        raise _Refused("unexpected split count")
    if tier["solves"] != dict(attempted=3, returned=3):
        raise _Refused("incomplete solves")
    for name, limit in meter.report["per_tier_calls"].items():
        cost = tier["costs"][name]
        if cost["attempted"] != limit or cost["returned"] != limit:
            raise _Refused("incomplete work")
    meter.guard()


def _charges(report):
    """A failed owner update exposes no per-owner progress. Charge all three as possible."""
    for tier in report["results"]:
        costs = tier["costs"]
        for backend, multiplier in (("serial", 1), ("partition", OWNERS)):
            calls = costs.get(backend + "_tick", {})
            tier[backend + "_projections"] = dict(
                attempted_upper_bound=multiplier * calls.get("attempted", 0),
                confirmed=multiplier * calls.get("returned", 0),
            )
        partition = costs.get("partition_tick", {})
        tier["logical_crossing_bytes"] = 8 * tier["crossings"] * partition.get("returned", 0)
        tier["logical_crossing_bytes_upper_bound"] = (
            8 * tier["crossings"] * partition.get("attempted", 0)
        )
        tier["elapsed_calls_ns"] = sum(sum(charge["ns"]) for charge in costs.values())
        tier["below_resolution"] = {name: charge["ns"].count(0) for name, charge in costs.items()}
        for key, suffix in (
            ("fits", "_fit"),
            ("train_predictions", "_train_score"),
            ("development_predictions", "_development_score"),
        ):
            tier[key] = {
                counter: sum(row[counter] for phase, row in costs.items() if phase.endswith(suffix))
                for counter in ("attempted", "returned")
            }


def _encode(report):
    return (json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def _run() -> tuple[bytes, bool]:
    report: Row = dict(
        **describe(),
        status="incomplete",
        phase="preflight",
        results=[],
        clock=vars(get_clock_info("perf_counter")),
        python=platform.python_version(),
        numpy=np.__version__,
        thread_limit_one={key: os.environ.get(key) == "1" for key in THREADS},
    )
    sampler = ProcessRssSampler(interval_seconds=0.005)
    meter = _Meter(report, sampler)
    try:
        with sampler:
            meter.guard()
            if not report["clock"]["monotonic"] or not 0 < report["clock"]["resolution"] <= 1:
                raise _Refused("clock unavailable")
            if not all(report["thread_limit_one"].values()):
                raise _Refused("thread preflight")
            if not 1 <= len(TIERS) <= 2:
                raise _Refused("tier count")
            for tier in TIERS:
                _tier(meter, *tier)
            report["phase"] = "finalize"
            _charges(report)
            for row in report["results"]:
                totals = {m: sum(row["costs"][m + "_tick"]["ns"]) for m in ("serial", "partition")}
                if any(value <= 0 for value in totals.values()):
                    raise _Refused("unresolved tick duration")
                row["tick_rates"] = {method: 66e9 / value for method, value in totals.items()}
            report["status"] = "complete"
            if len(_encode(report)) > LIMIT:
                raise _Refused("output limit")
            meter.guard()
        meter.guard()
        data = _encode(report)
        if len(data) > LIMIT:
            raise _Refused("final output limit")
        if not report["elapsed_ns"] <= perf_counter_ns() - meter.start <= WALL_NS:
            raise _Refused("final clock limit")
        return data, True
    except Exception as error:
        _charges(report)
        report.update(
            status="incomplete",
            error=type(error).__name__,
            reason=str(error) if isinstance(error, _Refused) else "phase failed",
        )
        for row in report["results"]:
            row.pop("tick_rates", None)
        try:
            meter.guard()
        except Exception:
            report["final_guard_failed"] = True
        data = _encode(report)
        if len(data) > LIMIT:
            for row in report["results"]:
                for cost in row["costs"].values():
                    cost["total_ns"] = sum(cost.pop("ns"))
            report["samples_omitted"] = True
            data = _encode(report)
        if len(data) > LIMIT:
            raise _Refused("incomplete receipt exceeds limit")
        return data, False


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--describe", action="store_true")
    choice.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.describe:
        print(json.dumps(describe(), indent=2, allow_nan=False))
        return 0
    try:
        with args.output.open("xb") as dest:
            data, ok = _run()
            if dest.write(data) != len(data):
                raise OSError("short receipt")
    except OSError as error:
        parser.error(str(error))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
