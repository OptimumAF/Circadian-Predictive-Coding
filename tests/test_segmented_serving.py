"""Bounded literal predictions and ticks only. No real waits or adaptation."""

from copy import copy
from dataclasses import replace

import pytest

from src.app.actor_shadow import ActorShadowRuntime
from src.app.resource_sharing import ResourceSharedRuntime, ServingPriorityGate
from src.app.scheduled_serving import ArrivalSchedule, ArrivalTails, ScheduledReader
from src.app.segmented_serving import SegmentedIncomplete, SegmentedReader, SegmentPlan
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.experience import LogicalClock
from src.core.resource_sharing import SharingLimits
from src.core.serving_latency import NativeCallTiming

FIRST = ArrivalSchedule(10, 10, 2, 12, 100)
SPENT: list[int] = []


class Script:
    def __init__(self, durations: tuple[int | None, ...]) -> None:
        self.tick = 0
        self.debits = 0
        self.starts: list[int] = []
        self.durations = durations

    def wait(self, stop, duration):
        self.tick += duration


class Actor:
    def __init__(self, script):
        self.script = script

    def fork(self):
        return Actor(self.script)

    def predict(self, features):
        script = self.script
        index = len(script.starts)
        if index >= script.debits:
            raise AssertionError("unpaid fake prediction")
        script.starts.append(script.tick)
        span = script.durations[index]
        if span is None:
            script.tick -= 1
            raise ArithmeticError("first port fault")
        script.tick += span
        return features + index

    def snapshot_state(self):
        return 0

    def train_batch(self, features, targets):
        pytest.fail("training forbidden")

    def restore_state(self, snapshot):
        pytest.fail("restore forbidden")


def fixture(monkeypatch, durations, *, plan=None, ticks=None):
    script = Script(durations)
    runtime: ActorShadowRuntime[int, int, int, int] = ActorShadowRuntime(
        Actor(script),
        actor_version="live",
        candidate_version="private",
        clock=LogicalClock(),
        budget=ToyBudgetSession(ToyExecutionBudget(max_training_updates=1), lambda: 0.0),
    )
    gate = ServingPriorityGate(SharingLimits(1, 1, 1), resource_available=lambda: True)
    shared = ResourceSharedRuntime(runtime, gate)
    predict = shared.predict

    def charge(features):
        # Pay before the real admission check, even for denied requests.
        if len(SPENT) >= 24 or script.debits >= len(durations):
            raise AssertionError("prediction allowance exhausted")
        SPENT.append(script.tick)
        script.debits += 1
        return predict(features)

    monkeypatch.setattr(shared, "predict", charge)
    if plan is None:
        plan = SegmentPlan(replace(FIRST, count=min(2, len(durations))), len(durations), ("live",))

    def clock():
        return script.tick if ticks is None else next(ticks)

    reader = SegmentedReader(plan, clock=clock, wait=script.wait)
    return reader, shared, script, gate


def verify(index, result):
    return result.actor_version == "live" and result.prediction == 8 + index


def test_global_intersections_charge_each_read_once_and_keep_cadence(monkeypatch):
    reader, shared, script, gate = fixture(monkeypatch, (24, 2, 2, 12, 0))
    alias = copy(reader)
    ledger = reader.run(shared, 8, verify=verify)
    assert script.starts == [10, 34, 36, 40, 52]
    assert script.debits == 5 and gate.snapshot().active_serving_requests == 0
    assert len(ledger.packed) == 5 * 18 and ledger.unattempted == 0
    rows = tuple(ledger.reads())
    assert [r.index for r in rows] == list(range(5))
    assert [r.due_ns for r in rows] == [10, 20, 30, 40, 50]
    assert [r.end_ns for r in rows] == [34, 36, 38, 52, 52]
    assert all(r.actor_version == "live" and r.verified and r.returned for r in rows)
    result = reader.summarize(
        (
            NativeCallTiming(10, 0, 10, True),
            NativeCallTiming(11, 10, 16, True),
            NativeCallTiming(12, 20, 22, True),
            NativeCallTiming(13, 32, 38, True),
            NativeCallTiming(14, 38, 40, True),
            NativeCallTiming(15, 41, 50, True),
            NativeCallTiming(16, 51, 51, True),
            NativeCallTiming(17, 52, 54, True),
        )
    )
    assert result.arrivals.start_delay == ArrivalTails(5, 2, 14, 14, 14)
    assert result.arrivals.service == ArrivalTails(5, 2, 24, 24, 24)
    assert result.arrivals.response == ArrivalTails(5, 12, 24, 24, 24)
    assert result.arrivals.missed_indices == (0, 1)
    assert result.arrivals.overlapping_indices == (0, 1, 2, 3)
    assert result.arrivals.overlapping_service == ArrivalTails(4, 2, 24, 24, 24)
    assert result.native_indices == (1, 2, 3, 5)
    assert result.intersections == 6 and result.intersection_ns == 23
    with pytest.raises(ValueError, match="spent"):
        alias.run(shared, 8, verify=verify)
    assert script.debits == 5


def test_original_reader_records_still_have_their_local_indices(monkeypatch):
    _, shared, script, _ = fixture(monkeypatch, (4, 6))
    single = ScheduledReader(FIRST, clock=lambda: script.tick, wait=script.wait)
    rows = single.run(shared, 8, verify=verify)
    assert [(r.index, r.start_ns, r.end_ns) for r in rows] == [(0, 10, 14), (1, 20, 26)]
    assert single.summarize(()).response == ArrivalTails(2, 4, 6, 6, 6)
    assert script.debits == 2


def refused(reader, shared, check=verify):
    with pytest.raises(SegmentedIncomplete) as error:
        reader.run(shared, 8, verify=check)
    with pytest.raises(ValueError, match="complete"):
        reader.summarize(())
    with pytest.raises(ValueError, match="spent"):
        reader.run(shared, 8, verify=verify)
    return error.value


def test_port_fault_and_closing_clock_failure_preserve_first_error(monkeypatch):
    reader, shared, script, _ = fixture(monkeypatch, (1, 1, None))
    failure = refused(reader, shared)
    assert isinstance(failure.__cause__, ArithmeticError)
    last = tuple(failure.ledger.reads())[-1]
    assert last.index == 2 and last.end_ns is None and not last.returned
    assert script.debits == 3 and failure.ledger.unattempted == 0


def test_gate_denial_counts_before_fake_dispatch(monkeypatch):
    reader, shared, script, gate = fixture(monkeypatch, (1,))
    with gate.serving():
        failure = refused(reader, shared)
    (attempt,) = failure.ledger.reads()
    assert not attempt.returned and attempt.end_ns == 10
    assert script.debits == 1 and not script.starts


def test_failed_verification_keeps_the_spent_global_prefix(monkeypatch):
    reader, shared, script, _ = fixture(monkeypatch, (1, 1, 1, 1, 1))
    failure = refused(reader, shared, lambda index, result: index < 2)
    rows = tuple(failure.ledger.reads())
    assert rows[2].returned and not rows[2].verified and rows[2].index == 2
    assert script.debits == len(rows) == 3 and failure.ledger.unattempted == 2


def test_cancel_inside_last_verification_blocks_complete_status(monkeypatch):
    reader, shared, script, _ = fixture(monkeypatch, (1, 1))

    def cancel(index, result):
        if index == 1:
            reader.cancel()
        return verify(index, result)

    failure = refused(reader, shared, cancel)
    assert script.debits == 2 and failure.ledger.unattempted == 0
    assert all(r.verified for r in failure.ledger.reads())


def test_cancel_without_admission(monkeypatch):
    reader, shared, script, _ = fixture(monkeypatch, (1,))
    reader.cancel()
    failure = refused(reader, shared)
    assert script.debits == 0 and failure.ledger.unattempted == 1


def test_absolute_stop_between_segments(monkeypatch):
    ticks = iter((0, 10, 11, 11, 11, 20, 21, 21, 100))
    reader, shared, script, _ = fixture(monkeypatch, (1, 1, 1), ticks=ticks)
    failure = refused(reader, shared)
    assert isinstance(failure.__cause__, TimeoutError)
    assert script.debits == 2 and failure.ledger.unattempted == 1


def test_clock_cannot_move_backwards_between_segments(monkeypatch):
    ticks = iter((0, 10, 11, 11, 11, 20, 21, 21, 20))
    reader, shared, script, _ = fixture(monkeypatch, (1, 1, 1), ticks=ticks)
    failure = refused(reader, shared)
    assert isinstance(failure.__cause__, ValueError)
    assert script.debits == 2 and failure.ledger.unattempted == 1


def test_version_outside_the_locked_dictionary_is_retained(monkeypatch):
    plan = SegmentPlan(replace(FIRST, count=1), 1, ("expected",))
    reader, shared, script, _ = fixture(monkeypatch, (1,), plan=plan)
    failure = refused(reader, shared)
    (last,) = failure.ledger.reads()
    assert script.debits == 1 and last.actor_version == "live" and not last.verified


def test_only_an_ordered_complete_bounded_native_ledger_can_be_joined(monkeypatch):
    reader, shared, script, _ = fixture(monkeypatch, (1, 1))
    with pytest.raises(ValueError, match="complete"):
        reader.summarize(())
    reader.run(shared, 8, verify=verify)
    one = NativeCallTiming(1, 10, 11, True)
    for invalid in (
        (replace(one, completed=False),),
        (object(),),
        (one, one),
        (one,) * 4097,
        (one, replace(one, start_ns=8, end_ns=9)),
    ):
        with pytest.raises(ValueError):
            reader.summarize(invalid)
    assert script.debits == 2


def test_touching_endpoints_and_exact_budget_are_inclusive(monkeypatch):
    reader, shared, script, _ = fixture(monkeypatch, (12,))
    reader.run(shared, 8, verify=verify)
    result = reader.summarize((NativeCallTiming(0, 22, 32, True),))
    assert not result.native_indices and result.intersection_ns == result.intersections == 0
    assert result.arrivals.overlapping_service == ArrivalTails(0, None, None, None, None)
    assert result.arrivals.missed_indices == () and script.debits == 1


def test_invalid_plans_refused_before_reading():
    for count in (0, True, 10, 32769):
        with pytest.raises(ValueError):
            SegmentPlan(replace(FIRST, stop_ns=1000, count=1), count, ("live",))
    for versions in ((), ("bad ",), ("a", "a"), ("x" * 257,), tuple(map(str, range(17)))):
        with pytest.raises(ValueError):
            SegmentPlan(FIRST, 4, versions)
    with pytest.raises(ValueError):
        SegmentPlan(replace(FIRST, origin_ns=2**64, stop_ns=2**64 + 20), 2, ("live",))
    with pytest.raises(ValueError):
        SegmentPlan(replace(FIRST, stop_ns=30), 3, ("live",))


def test_large_plan_derives_last_absolute_slot_without_constructing_readers():
    plan = SegmentPlan(ArrivalSchedule(10, 5, 4096, 12, 200000), 32768, ("initial", "new"))
    assert plan.byte_limit == 589824
    assert plan.segment(7).origin_ns == 10 + 7 * 4096 * 5
    assert plan.segment(7).stop_ns == 200000
    with pytest.raises(ValueError):
        plan.segment(8)
