"""Short fixed-arrival engineering pilot. A measurement requires a separate freeze."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
import os
from pathlib import Path

import numpy as np

from scripts import scheduled_feedback_window as window
from src.shared.process_memory import ProcessRssSampler

LIMIT = 4 * 1024**2
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def describe():
    return dict(
        protocol="scheduled_feedback_pilot_v1",
        order=["clean", "adverse"],
        model="2x4x1 BP seed 855, paired signed axes, initial output [.125,-.125,0,0], rate .15",
        reference=asdict(window.REFERENCE),
        policy=asdict(window.POLICY),
        training="four axis rows ±.82, adverse flips both new on 17–48, else old negative every 11",
        guard_magnitude=0.73,
        serving_magnitude=0.59,
        endpoint_magnitudes=[0.64, 0.68],
        packets=window.PACKETS,
        tick_ms=25,
        observation_offset_ms=80,
        stride_ticks=16,
        delay_cycle_ticks=[2, 4, 6],
        later_if_serving_ticks=4,
        guard_every=window.GUARD_EVERY,
        rollback_seconds=55,
        writer_tail_seconds=61,
        reader_stop_seconds=64,
        join_by_seconds=66,
        limits_per_arm=dict(
            decisions=3 * window.PACKETS,
            updates=window.PACKETS,
            scheduled_reads=window.SLOTS,
            period_ns=window.PERIOD,
            response_budget_ms=40,
            guard_calls=4 * (window.PACKETS // window.GUARD_EVERY),
            fingerprint_calls=2,
            endpoint_calls=4,
        ),
        pair_limits=dict(wall_ns=window.WALL, sampled_rss=window.RSS, report_bytes=LIMIT),
    )


def _endpoints(arm):
    # Only after both workers and both arms have finished. These labels never
    # enter an admission decision, the learner, a serving check or a guard.
    x = np.concatenate([window.axes(0.64), window.axes(0.68)])
    y = (x.sum(axis=1) > 0).astype(np.float64)
    scores = {}
    for name in ("initial", "candidate", "deployed", "final"):
        if window._digest(arm.states[name]) != arm.row["digests"][name]:
            raise ValueError("detached state changed before readout")
        probabilities = arm.detached(name, x, "endpoint")[:, 0]
        tasks = {}
        for task, indices in (("old", [0, 1, 4, 5]), ("new", [2, 3, 6, 7])):
            p, truth = probabilities[indices], y[indices]
            correct = int(np.count_nonzero((p >= 0.5) == truth))
            tasks[task] = dict(
                count=4,
                correct=correct,
                accuracy=correct / 4,
                utility=float(1 - np.mean((p - truth) ** 2)),
                probabilities=p.tolist(),
            )
        scores[name] = tasks
    if (
        scores["initial"] != scores["final"]
        or scores["deployed"] != scores["initial" if arm.publication is None else "candidate"]
    ):
        raise ValueError("detached actor outcomes differ")
    return scores


def _recovery(arm):
    guards = arm.row["guards"]
    rejected = [g["packet"] for g in guards if g["decision"] == "rejected"]
    # Recovery is the first subsequent pass after the first measured refusal.
    # A later regression remains visible in the full decision sequence.
    recovery = next(
        (
            g["packet"]
            for g in guards
            if rejected and g["packet"] > rejected[0] and g["decision"] == "accepted"
        ),
        None,
    )
    return dict(
        rejected_packets=rejected,
        first_subsequent_pass=recovery,
        published=arm.publication is not None,
        rollback_verified=arm.publication is not None,
    )


def _encode(report):
    return (json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _failed_receipt(report):
    try:
        data = _encode(report)
        if len(data) <= LIMIT:
            return data
    except (TypeError, ValueError, OverflowError, RecursionError):
        pass
    # Keep the independently captured work and event times if a malformed
    # application payload cannot be encoded. Never issue a second trial.
    keep = (
        "name",
        "failure",
        "started_ns",
        "ended_ns",
        "joined",
        "live_worker",
        "unreturned_work_unknown",
        "updates",
        "guard_calls",
        "prediction_calls",
        "progress",
        "sharing",
        "reader",
        "phases",
        "native",
        "unattempted_reads",
    )
    compact = dict(
        status="incomplete",
        error=report["error"],
        detail_omitted=True,
        started_ns=report["started_ns"],
        ended_ns=report["ended_ns"],
        memory=report.get("memory"),
        arms=[{k: arm[k] for k in keep if k in arm} for arm in report["arms"]],
    )
    data = _encode(compact)
    if len(data) > LIMIT:
        raise RuntimeError("failure summary exceeds bound")
    return data


def _run():
    pace = window.Pace()
    start = pace.now()
    deadline = start + window.WALL
    report = dict(
        plan=describe(),
        status="incomplete",
        arms=[],
        started_ns=start,
        threads={key: os.environ.get(key) == "1" for key in THREADS},
    )
    memory = ProcessRssSampler(interval_seconds=0.005)
    arms = []

    def guard():
        if pace.now() >= deadline or memory.snapshot().peak_bytes > window.RSS:
            raise RuntimeError("pair budget exceeded")

    try:
        with memory:
            if not all(report["threads"].values()):
                raise RuntimeError("require single-thread numeric settings")
            for name in report["plan"]["order"]:
                guard()
                row = dict(name=name, started_ns=pace.now(), joined=False)
                report["arms"].append(row)
                arm = window.Arm(row, memory, deadline, pace)
                arms.append(arm)
                try:
                    arm.execute()
                except Exception as error:
                    row["failure"] = dict(at_ns=pace.now(), kind=type(error).__name__)
                    raise
                finally:
                    row["ended_ns"] = pace.now()
                    arm.retain()
            if arms[0].row["digests"]["initial"] != arms[1].row["digests"]["initial"]:
                raise ValueError("unequal starting snapshots")
            scores = {}
            for arm in arms:
                guard()
                try:
                    scores[arm.row["name"]] = dict(tasks=_endpoints(arm), recovery=_recovery(arm))
                finally:
                    arm.retain()
            for arm in arms:
                counts = arm.row["prediction_calls"]
                expected = dict(
                    live=window.SLOTS,
                    guard=4 * (window.PACKETS // window.GUARD_EVERY),
                    endpoint=4,
                    fingerprint=1 + int(arm.publication is not None),
                )
                if any(
                    counts[k]["attempted"] != n or counts[k]["returned"] != n
                    for k, n in expected.items()
                ):
                    raise ValueError("unreconciled prediction counts")
            report["scores"] = scores
            preview = _encode(report)
            if len(preview) > LIMIT or memory.sample() is None:
                raise RuntimeError("unavailable RSS or excessive receipt size")
            guard()
        guard()
        report.update(status="complete", memory=asdict(memory.snapshot()), ended_ns=pace.now())
        data = _encode(report)
        guard()
        if len(data) > LIMIT:
            raise RuntimeError("receipt too large")
        return data, True
    except Exception as error:
        report.pop("scores", None)
        report.update(status="incomplete", error=type(error).__name__, ended_ns=pace.now())
        if memory.start_bytes is not None:
            report["memory"] = asdict(memory.snapshot())
        for item in report["arms"]:
            item.pop("latency", None)
        return _failed_receipt(report), False


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.describe:
        print(json.dumps(describe(), indent=2, allow_nan=False))
        return 0
    try:
        with args.output.open("xb") as output:
            data, complete = _run()
            if output.write(data) != len(data):
                raise OSError("partial write")
    except OSError as error:
        parser.error(str(error))
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
