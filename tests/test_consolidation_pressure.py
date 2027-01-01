"""Short controlled callbacks exercise the pressure protocol without a learner."""

import json
from threading import Event, current_thread
from time import sleep
from typing import Any

import pytest

from scripts import consolidation_pressure as study


def test_both_sides_progress_with_one_reader_and_monotonic_writer():
    writer = current_thread()
    readers = set()
    checkpoints = []
    report: dict[str, Any] = {}
    calls = 0

    def serve():
        readers.add(current_thread())
        sleep(0.001)

    def refuse(index):
        nonlocal calls
        assert current_thread() is writer and index == calls
        calls += 1
        sleep(0.001)

    def checkpoint(count):
        assert current_thread() is writer and count == calls
        checkpoints.append(count)

    study.pressure(serve, refuse, checkpoint, report, intervals=2, seconds=0.08)
    evidence = report["pressure"]
    assert len(readers) == 1 and writer not in readers and not readers.pop().is_alive()
    assert evidence["reader_stopped"] and len(json.dumps(evidence)) < 1024
    first, second = evidence["intervals"]
    assert checkpoints == [first["refusals"], calls]
    assert calls == first["refusals"] + second["refusals"] == evidence["refusals"]
    assert evidence["reads"] >= first["reads"] + second["reads"]
    for sample in (first, second):
        assert sample["reads"] > 0 and sample["refusals"] > 0
        assert sample["elapsed_seconds"] >= 0.08


@pytest.mark.parametrize("side", ["read", "refusal"])
def test_call_caps_are_independent_and_stop_before_an_extra_attempt(side):
    report: dict[str, Any] = {}
    counts = {"read": 0, "refusal": 0}

    def call(kind):
        counts[kind] += 1
        if kind != side:
            sleep(0.01)

    with pytest.raises(RuntimeError, match=f"{side} limit"):
        study.pressure(
            lambda: call("read"),
            lambda i: call("refusal"),
            lambda n: pytest.fail("unexpected checkpoint"),
            report,
            intervals=1,
            seconds=0.2,
            max_calls=3,
        )
    assert counts[side] == 3 and max(counts.values()) <= 3
    assert report["pressure"]["reader_stopped"]


def test_reader_failure_survives_a_later_writer_error():
    entered = Event()
    ready = Event()
    reader = []
    report: dict[str, Any] = {}

    def serve():
        reader.append(current_thread())
        ready.set()
        assert entered.wait(1)
        raise ValueError("reader failed")

    def refuse(index):
        assert ready.wait(1)
        entered.set()
        # The reader has stored its exception by the time it exits.
        reader[0].join(1)
        raise RuntimeError("writer failed")

    with pytest.raises(ValueError, match="reader failed"):
        study.pressure(serve, refuse, lambda n: None, report, intervals=1, seconds=0.2)
    assert report["pressure"]["reader_stopped"]
    assert report["pressure"]["reads"] == 0


@pytest.mark.parametrize("where", ["writer", "checkpoint"])
def test_main_thread_error_stops_reader_and_retains_completed_work(where):
    report: dict[str, Any] = {}

    def refuse(index):
        if index == 1 and where == "writer":
            raise ArithmeticError("writer")
        sleep(0.001)

    def checkpoint(n):
        raise ArithmeticError("checkpoint")

    with pytest.raises(ArithmeticError, match=where):
        study.pressure(lambda: sleep(0.001), refuse, checkpoint, report, intervals=2, seconds=0.08)
    evidence = report["pressure"]
    assert evidence["reader_stopped"]
    assert evidence["refusals"] >= 1
    assert len(evidence["intervals"]) == int(where == "checkpoint")


def test_stalled_reader_fails_progress_and_bounded_join_preserves_first_failure(monkeypatch):
    release = Event()
    reader = []
    report: dict[str, Any] = {}

    def serve():
        reader.append(current_thread())
        release.wait(2)

    monkeypatch.setattr(study, "JOIN_SECONDS", 0.01)
    try:
        with pytest.raises(RuntimeError, match="progress"):
            study.pressure(
                serve, lambda i: sleep(0.001), lambda n: None, report, intervals=1, seconds=0.08
            )
        assert not report["pressure"]["reader_stopped"]
        assert report["pressure"]["intervals"][0]["reads"] == 0
    finally:
        release.set()
        for worker in reader:
            worker.join(1)
            assert not worker.is_alive()


def test_last_checkpoint_cannot_hide_a_reader_timeout(monkeypatch):
    blocked = Event()
    release = Event()
    waiting = Event()
    report: dict[str, Any] = {}
    reader = set()

    def serve():
        reader.add(current_thread())
        if blocked.is_set():
            waiting.set()
            release.wait(2)
        sleep(0.001)

    def checkpoint(count):
        blocked.set()
        assert waiting.wait(1)

    monkeypatch.setattr(study, "JOIN_SECONDS", 0.01)
    try:
        with pytest.raises(TimeoutError, match="failed to stop"):
            study.pressure(
                serve, lambda i: sleep(0.001), checkpoint, report, intervals=1, seconds=0.08
            )
        assert not report["pressure"]["reader_stopped"]
    finally:
        release.set()
        for worker in reader:
            worker.join(1)
            assert not worker.is_alive()


@pytest.mark.parametrize(
    "kwargs", [dict(intervals=0), dict(intervals=61), dict(seconds=float("nan")), dict(max_calls=0)]
)
def test_invalid_bounds_refused_before_work(kwargs):
    def fail(*args):
        pytest.fail("unexpected callback")

    with pytest.raises(ValueError):
        study.pressure(fail, fail, fail, {}, **kwargs)
