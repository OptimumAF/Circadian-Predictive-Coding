"""Join one fixed pair of scheduled service windows. Measurement needs a separate freeze."""

from argparse import ArgumentParser
from base64 import b64encode
from collections.abc import Iterable
from dataclasses import asdict
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Event, Thread
from typing import Any
from weakref import ref

import numpy as np

from scripts.long_feedback_ledger import encode, failure_bytes
from scripts.long_feedback_schedule import SCHEDULE, validate_schedule
from scripts.long_feedback_writer import Writer
from scripts.run_scheduled_feedback import _endpoints
from scripts.scheduled_feedback_window import BASE, NEW, RSS, SECOND, Pace as PilotPace
from src.app.scheduled_serving import ArrivalSchedule, ScheduledRead
from src.app.segmented_serving import PackedReads, SegmentedIncomplete, SegmentedReader, SegmentPlan
from src.shared.process_memory import ProcessRssSampler, read_process_rss_bytes

Row = dict[str, Any]
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
WALL = 680 * SECOND  # Leave 20 seconds on the host clock for startup and shutdown.


class Pace:
    """Both clocks use the existing absolute schedule. Recheck an early OS wake."""

    now = staticmethod(PilotPace.now)

    def wait(self, stop: Event, ns: int) -> None:
        target = self.now() + ns
        while not stop.is_set():
            remaining = target - self.now()
            if remaining <= 0:
                break
            stop.wait(remaining / SECOND)


def _episodes(guards: list[Row]) -> list[Row]:
    episodes: list[Row] = []
    for guard in guards:
        packet = guard["packet"]
        open_run = episodes and episodes[-1]["next_pass"] is None
        if guard["decision"] == "rejected":
            if open_run:
                episodes[-1]["last_rejected"] = packet
            else:
                episodes.append(dict(first_rejected=packet, last_rejected=packet, next_pass=None))
        elif guard["decision"] != "accepted":
            raise ValueError("guard did not finish")
        elif open_run:
            episodes[-1]["next_pass"] = packet
    return episodes


def _counts(row: Row) -> None:
    costs = SCHEDULE.costs
    declared = {
        "live": (costs.scheduled_reads, 4),
        "guard": (costs.guard_calls, 2),
        "fingerprint": (1 + int(row.get("publication") is not None), 4),
        "endpoint": (4, 8),
    }
    expected = {
        key: dict(attempted=n, returned=n, rows_per_call=width)
        for key, (n, width) in declared.items()
    }
    train = dict(
        rows_per_call=4 * SCHEDULE.repeats,
        attempted=costs.native_updates,
        returned=costs.native_updates,
        attempted_rows=costs.train_rows,
        returned_rows=costs.train_rows,
    )
    for key, target in (("prediction_calls", expected), ("train_calls", train)):
        if json.dumps(row.get(key), sort_keys=True) != json.dumps(target, sort_keys=True):
            raise ValueError("unreconciled " + key)


def _stable(row: Row, reads: Iterable[ScheduledRead]) -> dict[str, int]:
    published = row.get("publication") is not None
    phases = [p for p in row["phases"] if p["name"] in ("commit", "rollback")]
    if [p["name"] for p in phases] != (["commit", "rollback"] if published else []):
        raise ValueError("unexpected publication sequence")
    if published:
        start, end = phases
        if not (
            start["returned"]
            and end["returned"]
            and start["start_ns"] <= start["end_ns"] < end["start_ns"] <= end["end_ns"]
        ):
            raise ValueError("invalid transition intervals")
    counts = dict(before=0, during=0, after=0, transition=0)
    for r in reads:
        if (
            r.end_ns is None
            or not r.returned
            or not r.verified
            or r.start_ns > r.end_ns
            or r.actor_version not in (BASE, NEW)
        ):
            raise ValueError("incomplete read")
        if not published or r.end_ns <= start["start_ns"]:
            window = "before"
        elif r.start_ns >= end["end_ns"]:
            window = "after"
        elif r.start_ns >= start["end_ns"] and r.end_ns <= end["start_ns"]:
            window = "during"
        else:
            counts["transition"] += 1
            continue
        if r.actor_version != (NEW if window == "during" else BASE):
            raise ValueError("served state outside its interval")
        counts[window] += 1
    if not counts["before"] or published and not (counts["during"] and counts["after"]):
        raise ValueError("missing stable service interval")
    return counts


def _save_reads(row: Row, ledger: PackedReads | None) -> None:
    live: Row = dict(rows_per_call=4, attempted=None, returned=None)
    row.setdefault("prediction_calls", {})["live"] = live
    if ledger is None:
        row.update(unattempted_reads=None, unreturned_work_unknown=True)
        return
    row.update(
        packed=b64encode(ledger.packed).decode("ascii"),
        packed_sha256=sha256(ledger.packed).hexdigest(),
        packed_bytes=len(ledger.packed),
        unexpected_version=ledger.unexpected_version,
        unattempted_reads=ledger.unattempted,
    )
    live.update(
        attempted=ledger.plan.count - ledger.unattempted,
        returned=sum(r.returned for r in ledger.reads()),
    )
    row["known_service_ns"] = sum(
        r.end_ns - r.start_ns for r in ledger.reads() if r.end_ns is not None
    )
    row["service_ns"] = (
        None if any(r.end_ns is None for r in ledger.reads()) else row["known_service_ns"]
    )


def _serve(arm: Any, reader: SegmentedReader, result: Row) -> None:
    def verify(index: int, response: Any) -> bool:
        expected = arm.expected.get(response.actor_version)
        return expected is not None and np.array_equal(response.prediction, expected)

    try:
        result["started_ns"] = arm.pace.now()
        result["ledger"] = reader.run(arm.shared, arm.query, verify=verify)
    except BaseException as exc:
        arm.failed.set()
        if isinstance(exc, SegmentedIncomplete):
            result["ledger"] = exc.ledger
        result["failure"] = type(exc.__cause__ or exc).__name__
    finally:
        try:
            result["ended_ns"] = arm.pace.now()
        except BaseException as exc:
            arm.failed.set()
            result.setdefault("failure", type(exc).__name__)


def _window(arm: Any) -> None:
    row, now = arm.row, arm.pace.now
    origin = arm.prepare()
    first = ArrivalSchedule(
        origin,
        SCHEDULE.period_ns,
        SCHEDULE.chunks[0].slots,
        SCHEDULE.response_budget_ns,
        origin + SCHEDULE.reader_stop_ns,
    )
    plan = SegmentPlan(first, SCHEDULE.costs.scheduled_reads, (BASE, NEW))
    reader = SegmentedReader(plan, clock=now, wait=arm.pace.wait)
    result: Row = {}
    worker = Thread(target=_serve, args=(arm, reader, result), daemon=True)
    cutoff = min(arm.deadline, origin + SCHEDULE.join_by_ns)
    ledger = None
    row.update(live_worker=True, joined=False)
    try:
        worker.start()
    except RuntimeError:
        # A refused thread creation must not hide the prepared fingerprint.
        if worker.ident is None:
            row["live_worker"] = False
        _save_reads(row, None)
        raise
    try:
        arm._writer()
    except BaseException:
        reader.cancel()
        cutoff = min(cutoff, now() + 2 * SECOND)
        raise
    finally:
        try:
            worker.join(max(0, cutoff - now()) / SECOND)
            live = worker.is_alive()
        except BaseException:
            reader.cancel()
            _save_reads(row, None)
            raise
        row.update(live_worker=live, joined=not live, join_by_ns=cutoff, join_return_ns=now())
        if live:
            reader.cancel()
            _save_reads(row, None)
        else:
            ledger = result.pop("ledger", None)
            row["reader"] = result
            _save_reads(row, ledger)
    if (
        live
        or row["join_return_ns"] >= cutoff
        or arm.failed.is_set()
        or ledger is None
        or ledger.unattempted
    ):
        raise RuntimeError("unresolved service or missed join")
    if "failure" in result or not (
        row["started_ns"] <= result["started_ns"] <= result["ended_ns"] <= row["join_return_ns"]
    ):
        raise RuntimeError("invalid reader clock interval")
    arm._growth(len(SCHEDULE.packets))
    arm.reconcile_writer()
    row["stable_reads"] = _stable(row, ledger.reads())
    summary = reader.summarize(tuple(arm.observer.calls))
    row["latency"] = asdict(summary.arrivals)
    row["intersections"] = dict(
        native_indices=summary.native_indices,
        count=summary.intersections,
        duration_ns=summary.intersection_ns,
    )


def _one_arm(row: Row, memory: ProcessRssSampler, deadline: int, pace: Any) -> Any:
    arm = Writer(row, memory, deadline, pace)
    try:
        _window(arm)
        return arm.detach_endpoints(), ref(arm.runtime)
    except Exception as error:
        row["failure"] = dict(kind=type(error).__name__, at_ns=pace.now())
        raise
    finally:
        row["ended_ns"] = pace.now()
        # A stranded predictor can still hold a lease. Do not take more
        # locks or publish apparently final counters in that case.
        if not row.get("live_worker"):
            arm.retain_writer()


def describe() -> Row:
    return dict(
        protocol="long_feedback_pair_v1",
        order=["clean", "adverse"],
        costs=asdict(validate_schedule(SCHEDULE)),
        schedule=asdict(SCHEDULE),
        versions=[BASE, NEW],
        record_format="<QQBB",
        wall_ns=WALL,
        rss_limit=RSS,
        host_seconds=700,
        json_bytes=20 * 1024**2,
        thread_variables=THREADS,
    )


def _run(*, receipt: Row | None = None) -> tuple[bytes, bool]:
    pace = Pace()
    started = pace.now()
    deadline = started + WALL
    report: Row = {} if receipt is None else receipt
    report.update(
        status="incomplete",
        plan=describe(),
        arms=[],
        started_ns=started,
        threads={key: os.environ.get(key) for key in THREADS},
    )
    fault = Event()

    def current() -> int:
        try:
            sample = read_process_rss_bytes()
            if type(sample) is not int or not 0 < sample <= RSS or fault.is_set():
                raise RuntimeError("invalid RSS or previous sample failure")
            return sample
        except Exception:
            fault.set()
            raise

    memory = ProcessRssSampler(read_rss_bytes=current, interval_seconds=0.005)

    def guard() -> int:
        sample = memory.sample()
        if sample is None or fault.is_set() or pace.now() >= deadline:
            raise RuntimeError("missing memory or pair limit")
        return sample

    try:
        if set(report["threads"].values()) != {"1"}:
            raise ValueError("require single-thread math settings")
        with memory:
            handles = []
            for name in report["plan"]["order"]:
                row: Row = dict(name=name, started_ns=pace.now(), joined=False, setup_rss=guard())
                report["arms"].append(row)
                handle, runtime = _one_arm(row, memory, deadline, pace)
                handles.append(handle)
                gc.collect()
                if runtime() is not None:
                    raise RuntimeError("runtime retained after quiescence")
                row["released_rss"] = guard()
                row["retained_train_bytes_before_release"] = SCHEDULE.costs.train_payload_bytes
            if handles[0].row["digests"]["initial"] != handles[1].row["digests"]["initial"]:
                raise ValueError("unequal initial state")
            scores = {}
            for handle in handles:
                guard()
                try:
                    scores[handle.row["name"]] = dict(
                        tasks=_endpoints(handle), refusals=_episodes(handle.row["guards"])
                    )
                finally:
                    handle.retain_writer()
                _counts(handle.row)
            report["scores"] = scores
            report["preview_bytes"] = len(encode(report))
            guard()
        guard()
        report.update(
            status="complete",
            memory=asdict(memory.snapshot()),
            ended_ns=pace.now(),
            measurement_end="after_preview_before_final_encoding_and_postflight",
        )
        data = encode(report)
        guard()
        return data, True
    except Exception as error:
        report.update(status="incomplete", error=type(error).__name__, ended_ns=pace.now())
        if memory.start_bytes is not None:
            report["memory"] = asdict(memory.snapshot())
        return failure_bytes(report), False


def _write(stream: Any, data: bytes) -> None:
    if stream.write(data) != len(data):
        raise OSError("partial receipt")
    stream.flush()


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.describe:
        print(json.dumps(describe(), sort_keys=True, allow_nan=False))
        return 0
    sidecar = args.output.with_name(args.output.name + ".failure")
    if sidecar.exists():
        parser.error("a failure receipt already exists")
    report: Row = {}
    try:
        with args.output.open("xb") as stream:
            data, complete = _run(receipt=report)
            _write(stream, data)
    except OSError:
        if report:
            report.update(status="incomplete", error="WriteError")
            partial = failure_bytes(report)
            # Keep the original partial stream. An I/O failure here is also terminal.
            if len(partial) <= 1024**2:
                with sidecar.open("xb") as log:
                    _write(log, partial)
        raise
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
