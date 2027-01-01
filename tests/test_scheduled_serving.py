"""Invented actor replies, monotonic ticks and native intervals. No real sleeps."""

from copy import copy
from dataclasses import replace

import pytest

from src.app.actor_shadow import ActorShadowRuntime
from src.app.resource_sharing import ResourceSharedRuntime, ServingPriorityGate
from src.app.scheduled_serving import (
    ArrivalSchedule,
    ArrivalTails,
    ScheduledReader,
    ScheduledServingIncomplete,
)
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.experience import LogicalClock
from src.core.resource_sharing import SharingLimits
from src.core.serving_latency import NativeCallTiming


PLAN = ArrivalSchedule(origin_ns=10, period_ns=10, count=4, response_budget_ns=12, stop_ns=100)


class Script:
    def __init__(self, durations):
        self.time = 0
        self.waits: list[int] = []
        self.calls: list[int] = []
        self.durations = durations

    def wait(self, stop, ns):
        self.waits.append(ns)
        self.time += ns


class Actor:
    def __init__(self, script):
        self.script = script

    def fork(self):
        return Actor(self.script)

    def predict(self, features):
        index = len(self.script.calls)
        self.script.calls.append(self.script.time)
        duration = self.script.durations[index]
        if duration is None:
            raise RuntimeError("scripted failure")
        self.script.time += duration
        return features + index

    def snapshot_state(self):
        return 0

    def train_batch(self, features, targets):
        pytest.fail("unexpected training")

    def restore_state(self, snapshot):
        pytest.fail("unexpected restore")


def fixture(durations=(24, 2, 2, 12), plan=PLAN, wait=None):
    script = Script(durations)
    runtime: ActorShadowRuntime[int, int, int, int] = ActorShadowRuntime(
        Actor(script),
        actor_version="live",
        candidate_version="private",
        clock=LogicalClock(),
        budget=ToyBudgetSession(ToyExecutionBudget(max_training_updates=1), lambda: 0.0),
    )
    gate = ServingPriorityGate(SharingLimits(1, 1, 1), resource_available=lambda: True)
    reader = ScheduledReader(plan, clock=lambda: script.time, wait=wait or script.wait)
    return reader, ResourceSharedRuntime(runtime, gate), script, gate


def verify(index, result):
    return result.actor_version == "live" and result.prediction == 5 + index


def test_slow_prediction_preserves_due_times_and_charges_queued_arrivals():
    reader, shared, script, gate = fixture()
    rows = reader.run(shared, 5, verify=verify)
    assert script.calls == [10, 34, 36, 40]
    assert script.waits == [10, 2]
    assert [r.due_ns for r in rows] == [10, 20, 30, 40]
    assert [r.end_ns for r in rows] == [34, 36, 38, 52]
    assert all(r.actor_version == "live" and r.returned and r.verified for r in rows)
    assert gate.snapshot().active_serving_requests == 0
    tails = reader.summarize(())
    assert tails.service == ArrivalTails(4, 2, 24, 24, 24)
    assert tails.start_delay == ArrivalTails(4, 0, 14, 14, 14)
    assert tails.response == ArrivalTails(4, 12, 24, 24, 24)
    assert tails.missed_indices == (0, 1)
    assert tails.overlapping_service == ArrivalTails(0, None, None, None, None)
    with pytest.raises(ValueError, match="spent"):
        reader.run(shared, 5, verify=verify)


def test_only_positive_service_intersections_count_once_across_native_blocks():
    reader, shared, _, _ = fixture()
    reader.run(shared, 5, verify=verify)
    tails = reader.summarize(
        (
            NativeCallTiming(14, 0, 10, True),
            NativeCallTiming(16, 21, 24, True),  # read 1 is queued only
            NativeCallTiming(17, 27, 34, True),
            NativeCallTiming(18, 35, 35, True),
            NativeCallTiming(19, 36, 46, True),
            NativeCallTiming(20, 52, 55, True),
        )
    )
    assert tails.overlapping_indices == (0, 2, 3)
    assert tails.overlapping_service == ArrivalTails(3, 12, 24, 24, 24)


def test_late_worker_and_slow_verification_do_not_shift_the_original_schedule():
    reader, shared, script, _ = fixture((1, 1, 1, 1))
    script.time = 14

    def delayed(index, result):
        if not index:
            script.time += 12
        return verify(index, result)

    rows = reader.run(shared, 5, verify=delayed)
    assert script.calls == [14, 27, 30, 40]
    assert rows[0].end_ns == 15
    assert rows[1].due_ns == 20


@pytest.mark.parametrize("fault", ["predict", "verify", "cancel", "deadline", "clock"])
def test_paid_failures_are_terminal_even_if_the_read_returned(fault):
    duration = dict(predict=None, deadline=80, clock=-1).get(fault, 1)
    reader, shared, script, gate = fixture((1, duration))
    alias = copy(reader)

    def check(index, result):
        if index == 1:
            if fault == "cancel":
                reader.cancel()
            if fault == "verify":
                return False
        return verify(index, result)

    with pytest.raises(ScheduledServingIncomplete) as failure:
        reader.run(shared, 5, verify=check)
    assert len(failure.value.reads) == failure.value.unattempted == 2
    first, last = failure.value.reads
    assert first.verified and first.returned
    assert last.returned == (fault != "predict")
    assert last.verified == (fault == "cancel")
    assert (last.end_ns is None) == (fault == "clock")
    assert gate.snapshot().active_serving_requests == 0
    with pytest.raises(ValueError, match="complete"):
        reader.summarize(())
    for used in (reader, alias):
        with pytest.raises(ValueError, match="spent"):
            used.run(shared, 5, verify=verify)
    assert script.calls == [10, 20]


def test_cancellation_interrupts_wait_without_request():
    reader, shared, script, _ = fixture(wait=lambda stop, ns: stop.set())
    with pytest.raises(ScheduledServingIncomplete) as failure:
        reader.run(shared, 5, verify=verify)
    assert not script.calls and failure.value.unattempted == 4


def test_cancel_inside_last_verification_still_blocks_complete_summary():
    reader, shared, script, _ = fixture()

    def cancel_last(index, result):
        if index == 3:
            reader.cancel()
        return verify(index, result)

    with pytest.raises(ScheduledServingIncomplete) as failure:
        reader.run(shared, 5, verify=cancel_last)
    assert failure.value.unattempted == 0 and len(script.calls) == 4
    with pytest.raises(ValueError):
        reader.summarize(())


@pytest.mark.parametrize(
    "changes",
    [
        dict(period_ns=0),
        dict(origin_ns=True),
        dict(count=0),
        dict(count=4097),
        dict(response_budget_ns=-1),
        dict(stop_ns=40),
        dict(stop_ns=3_600_000_000_011),
    ],
)
def test_invalid_or_unbounded_schedule(changes):
    with pytest.raises(ValueError):
        replace(PLAN, **changes)


def test_refuse_partial_or_nonserial_writer_and_zero_span_read():
    reader, shared, _, _ = fixture((0, 1, 1, 1))
    reader.run(shared, 5, verify=verify)
    assert reader.summarize((NativeCallTiming(0, 9, 11, True),)).overlapping_indices == ()
    with pytest.raises(ValueError):
        reader.summarize((NativeCallTiming(0, 9, 11, False),))
    with pytest.raises(ValueError):
        reader.summarize((NativeCallTiming(0, 9, 11, True), NativeCallTiming(1, 10, 12, True)))


def test_nested_request_never_reaches_gate():
    reader, shared, script, _ = fixture()

    def nested(index, result):
        with pytest.raises(ValueError, match="spent"):
            reader.run(shared, 5, verify=verify)
        return verify(index, result)

    reader.run(shared, 5, verify=nested)
    assert len(script.calls) == 4


def test_first_prediction_error_survives_closing_clock_failure(monkeypatch):
    reader, shared, script, _ = fixture()

    def broken(features):
        script.time -= 1
        raise RuntimeError("first failure")

    monkeypatch.setattr(shared, "predict", broken)
    with pytest.raises(ScheduledServingIncomplete) as failure:
        reader.run(shared, 5, verify=verify)
    assert str(failure.value.__cause__) == "first failure"
    (attempt,) = failure.value.reads
    assert not attempt.returned and attempt.end_ns is None


def test_early_wakeup_stops_before_admission():
    reader, shared, script, _ = fixture(wait=lambda stop, ns: None)
    with pytest.raises(ScheduledServingIncomplete) as failure:
        reader.run(shared, 5, verify=verify)
    assert not script.calls and failure.value.unattempted == 4
