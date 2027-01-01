"""Prospective dense and serial sparse delayed first-action accounting.

See docs/dense-cue-readout.md. Measurement requires a separate admission.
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

import numpy as np

from src.core.sparse_recurrence import SparseRecurrence, validate_recurrent_state
from src.shared.process_memory import ProcessRssSampler
from scripts.run_partition_cue_readout import (
    DEV,
    TRAIN,
    OFFSETS,
    WEIGHTS,
    SEED,
    RIDGE,
    THREADS,
    WALL_NS,
    RSS,
    LIMIT,
    Row,
    _Refused,
    _action,
    _drives,
    _encode,
    _fit,
    _graph,
    _score,
    _serial_tick,
    _step,
)

TIERS = ((300, 1200), (3000, 12000))
METHODS = ("serial", "dense")
TOL = 1e-12


def describe() -> Row:
    """Return the complete, non-selectable matrix without constructing inputs."""
    return dict(
        protocol="dense_cue_first_action_v1",
        tiers=TIERS,
        train=TRAIN,
        development=DEV,
        methods=METHODS,
        atol=TOL,
        rtol=TOL,
        reference="serial",
        offsets=OFFSETS,
        weights=WEIGHTS,
        seed=SEED,
        timing="perf_counter_ns raw deltas, zero means unresolved, positive tick sums required",
        penalty=RIDGE,
        tie_action=0,
        setup_scope="one sparse graph and one dense matrix per width, shared across resets",
        trace_scope="both detached row copies timed separately from ticks",
        train_ticks=sum(1 + delay for _, delay, _ in TRAIN),
        development_ticks=sum(1 + delay for _, delay, _ in DEV),
        caps=dict(
            constructions=4,
            ticks=264,
            trace_writes=264,
            paired_ticks=132,
            solves=4,
            train_predictions=24,
            development_predictions=32,
            first_steps=32,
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
            serial_setup=1,
            dense_setup=1,
            serial_tick=66,
            serial_trace=66,
            dense_tick=66,
            dense_trace=66,
            compare=66,
            step=16,
            **{method + "_fit": 1 for method in METHODS},
            **{method + "_train_score": 6 for method in METHODS},
            **{method + "_development_score": 8 for method in METHODS},
        ),
        threads=THREADS,
        scope="one first action after passive delay, fixed serial then dense per tick",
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
        if work["attempted"] >= len(METHODS):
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


def _dense(width, src, dst, weights):
    # SparseRecurrence has already verified the directed edges are unique.
    matrix = np.zeros((width, width), dtype=np.float64)
    matrix[src, dst] = weights
    matrix.setflags(write=False)
    return matrix


def _dense_tick(matrix, state, drive):
    validate_recurrent_state(state, len(drive))
    with np.errstate(over="raise", invalid="raise"):
        successor = np.tanh(state @ matrix + drive)
    validate_recurrent_state(successor, len(drive))
    return successor


def _compare(dense, serial):
    """Return the first differing lane and the largest absolute residual."""
    if dense.shape != serial.shape or dense.ndim != 1:
        raise _Refused("comparison shape")
    if not np.isfinite(dense).all() or not np.isfinite(serial).all():
        raise _Refused("nonfinite comparison")
    with np.errstate(over="raise", invalid="raise"):
        delta = np.abs(dense - serial)
        matches = np.isclose(dense, serial, rtol=TOL, atol=TOL)
    if not matches.all():
        return int(np.flatnonzero(~matches)[0]), None
    return None, float(delta.max())


def _require_pair(tier, field, dense, serial, comparison):
    index, residual = comparison
    if index is not None:
        tier["discrepancy"] = dict(
            field=field, index=index, dense=float(dense[index]), serial=float(serial[index])
        )
        raise _Refused(field + " differs")
    tier["maximum_absolute_error"][field] = max(tier["maximum_absolute_error"][field], residual)


def _features(meter, tier, arrays, start, delay, cue):
    width = tier["width"]
    serial, dense, signs = arrays
    drives = meter.call("drives", _drives, signs, start, delay, cue)
    if (
        drives.shape != (delay + 1, width)
        or drives.dtype != np.float64
        or not np.isfinite(drives).all()
    ):
        raise _Refused("invalid drives")
    drives.setflags(write=False)
    episode = dict(
        public_prefix=(start / 2, cue, delay),
        tick_count=len(drives),
        drive_bytes=drives.nbytes,
        trace_bytes=drives.nbytes,
        drive_sha256=sha256(drives.data).hexdigest(),
        verified=0,
    )
    tier["episodes"].append(episode)
    states = {name: np.zeros(width, dtype=np.float64) for name in METHODS}
    traces = {name: np.empty_like(drives) for name in METHODS}
    for tick, drive in enumerate(drives):
        episode["tick"] = tick + 1
        for name, graph, advance in (
            ("serial", serial, _serial_tick),
            ("dense", dense, _dense_tick),
        ):
            successor = meter.call(name + "_tick", advance, graph, states[name], drive)
            validate_recurrent_state(successor, width)
            states[name] = successor
            meter.call(name + "_trace", np.copyto, traces[name][tick], successor)
        actual, reference = traces["dense"][tick], traces["serial"][tick]
        check = meter.call("compare", _compare, actual, reference)
        _require_pair(tier, "state", actual, reference, check)
        episode["verified"] += 1
        tier["verified_ticks"] += 1
    for name, trace in traces.items():
        episode[name + "_trace_sha256"] = sha256(trace.data).hexdigest()
    return states


def _train(meter, tier, arrays):
    rows = [_features(meter, tier, arrays, start, delay, goal // 2) for start, delay, goal in TRAIN]
    labels = np.array([goal // 2 for _, _, goal in TRAIN], dtype=np.float64)
    heads = {}
    for name in METHODS:
        features = [row[name] for row in rows]
        head = meter.call(name + "_fit", _fit, features, labels, meter.solve)
        validate_recurrent_state(head, tier["width"] + 1)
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

    reference, candidate = heads["serial"], heads["dense"]
    _require_pair(tier, "head", candidate, reference, _compare(candidate, reference))
    scores_a = np.asarray(tier["methods"]["serial"]["train_scores"])
    scores_b = np.asarray(tier["methods"]["dense"]["train_scores"])
    _require_pair(tier, "train score", scores_b, scores_a, _compare(scores_b, scores_a))
    return heads


def _develop(meter, tier, arrays, heads):
    for case in DEV:
        start, delay, goal = case
        rows = _features(meter, tier, arrays, start, delay, goal // 2)
        scores = {
            name: meter.call(name + "_development_score", _score, heads[name], rows[name])
            for name in METHODS
        }
        actions = {name: _action(score) for name, score in scores.items()}
        tier["episodes"][-1]["scores"] = scores
        dense, serial = np.array([scores["dense"]]), np.array([scores["serial"]])
        _require_pair(tier, "development score", dense, serial, _compare(dense, serial))
        if actions["dense"] != actions["serial"]:
            tier["discrepancy"] = dict(field="action", scores=scores, actions=actions)
            raise _Refused("action differs")
        moves = {}
        for name, score in scores.items():
            action = actions[name]
            moves[name] = meter.call("step", _step, start, goal, action)
            tier["methods"][name]["decisions"].append(
                dict(
                    case=case,
                    score=score,
                    action=action,
                    correct=action == int(goal > 0),
                    margin=score * (goal // 2),
                    **moves[name],
                )
            )
        if moves["serial"] != moves["dense"]:
            tier["discrepancy"] = dict(field="step", **moves)
            raise _Refused("step differs")
    for arm in tier["methods"].values():
        decisions = arm["decisions"]
        arm["correct"] = sum(item["correct"] for item in decisions)
        arm["both_correct"] = sum(
            a["correct"] and b["correct"]
            for a, b in zip(decisions[::2], decisions[1::2], strict=True)
        )
        arm["accuracy"] = arm["correct"] / len(DEV)
        arm["endpoints"] = sum(int(item["terminal"]) for item in decisions)


def _tier(meter, width, edges):
    if type(width) is not int or not 1 <= width <= 3000 or edges != width * 4:
        raise _Refused("invalid tier bounds")
    tier: Row = dict(
        width=width,
        edges=edges,
        maximum_absolute_error={
            k: 0.0 for k in ("state", "head", "train score", "development score")
        },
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
    tier["encoder_bytes"] = signs.nbytes
    tier["state_bytes"] = 8 * width
    tier["inputs_sha256"] = sha256(b"".join(array.tobytes() for array in arrays)).hexdigest()
    if (
        len(s) != edges
        or tier["graph_bytes"] != 24 * edges
        or signs.shape != (2, width)
        or signs.dtype != np.float64
        or not np.isfinite(signs).all()
    ):
        raise _Refused("graph layout")
    if (
        len(TRAIN) != 6
        or len(DEV) != 8
        or meter.report["train_ticks"] != 18
        or meter.report["development_ticks"] != 48
    ):
        raise _Refused("case limit")

    serial = meter.call("serial_setup", SparseRecurrence, width, s, d, w)
    tier["sparse_bytes"] = serial.storage_bytes
    if (
        type(serial) is not SparseRecurrence
        or serial.edges != edges
        or serial.storage_bytes != 24 * edges
    ):
        raise _Refused("serial graph mismatch")
    dense = meter.call("dense_setup", _dense, width, s, d, w)
    tier["dense_bytes"] = dense.nbytes
    if dense.shape != (width, width) or dense.dtype != np.float64 or dense.nbytes != 8 * width**2:
        raise _Refused("dense graph mismatch")
    paired = serial, dense, signs
    tier["split"] = "train"
    heads = _train(meter, tier, paired)
    tier["phase_counts"]["train"] = tier["verified_ticks"]
    tier["split"] = "development"
    _develop(meter, tier, paired, heads)
    tier["phase_counts"]["development"] = tier["verified_ticks"] - tier["phase_counts"]["train"]
    if tier["phase_counts"] != {"train": 18, "development": 48}:
        raise _Refused("unexpected split count")
    if tier["solves"] != dict(attempted=2, returned=2):
        raise _Refused("incomplete solves")
    for name, limit in meter.report["per_tier_calls"].items():
        cost = tier["costs"][name]
        if cost["attempted"] != limit or cost["returned"] != limit:
            raise _Refused("incomplete work")
    meter.guard()


def _charges(report):
    for tier in report["results"]:
        costs = tier["costs"]
        tier["trace_write_bytes"] = {
            name: {
                counter: tier["state_bytes"] * costs.get(name + "_trace", {}).get(counter, 0)
                for counter in ("attempted", "returned")
            }
            for name in METHODS
        }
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
            if not 1 <= len(TIERS) <= 2 or len(set(TIERS)) != len(TIERS):
                raise _Refused("tier count")
            for tier in TIERS:
                _tier(meter, *tier)
            report["phase"] = "finalize"
            _charges(report)
            for row in report["results"]:
                totals = {m: sum(row["costs"][m + "_tick"]["ns"]) for m in METHODS}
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
            row.pop("maximum_absolute_error", None)
            for arm in row["methods"].values():
                for key in ("correct", "both_correct", "accuracy", "endpoints", "train_mse"):
                    arm.pop(key, None)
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
