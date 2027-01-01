"""Check ownership before entry and irreversible work after guard eight."""

from contextlib import ExitStack

from guarded_cycle_fixtures import ORIGIN, make_guarded
import pytest

from scripts.feedback_guard_meter import GuardWork
from scripts.feedback_packet_writer import PacketTiming
from scripts.feedback_train_blocks import RestorationWork
from src.app.resource_sharing import ServingPriorityGate
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.resource_sharing import SharingLimits


@pytest.mark.parametrize("history", ["short", "wide_poll", "admitted", "deferred"])
def test_guarded_gate_requires_fresh_full_geometry(monkeypatch, history):
    limits = SharingLimits(1, 3 if history == "short" else 512, 2 if history == "wide_poll" else 1)
    gate = ServingPriorityGate(limits, resource_available=lambda: history != "deferred")
    if history in ("admitted", "deferred"):
        with gate.training() as reservation:
            assert reservation.allowed is (history == "admitted")
    prior = gate.snapshot()
    with pytest.raises(ValueError):
        make_guarded(monkeypatch, gate=gate)
    assert gate.snapshot() == prior


@pytest.mark.parametrize("history", ["excess", "update", "replay"])
def test_guarded_budget_cannot_reuse_work_or_offer_extra_updates(monkeypatch, history):
    limit = ToyExecutionBudget(max_training_updates=513 if history == "excess" else 512)
    budget = ToyBudgetSession(limit, lambda: 0.0)
    if history == "update":
        budget.record_update()
    if history == "replay":
        budget.record_replay(1)
    with pytest.raises(ValueError):
        make_guarded(monkeypatch, budget=budget)
    assert budget.updates_completed == int(history == "update")
    assert budget.replay_examples_completed == int(history == "replay")


def test_deadline_cannot_borrow_the_rollback_tail(monkeypatch):
    with pytest.raises(ValueError):
        make_guarded(monkeypatch, deadline_ns=ORIGIN + 311_000_000_001)


@pytest.mark.parametrize("blocked", [True, False], ids=["twice-deferred", "uncertain-sink"])
def test_ninth_packet_stop_preserves_first_guard_and_original_charges(monkeypatch, blocked):
    lane = make_guarded(monkeypatch)
    cycle = lane.cycle
    train = lane.train
    observed: list[int] = []
    checked = []
    fault = RuntimeError("inert sink failed")

    def observe(number):
        assert number == len(observed) + 1 <= 9
        observed.append(number)
        return lane.observe(number)

    def sink(x, y):
        if len(observed) == 9:
            assert not blocked
            raise fault
        return train(x, y)

    with ExitStack() as serving:

        def guard(number):
            assert number == lane.budget.updates_completed == len(cycle.work.applied) == 8
            assert not lane.gate.snapshot().training_active
            checked.append(lane.now)
            if blocked:
                serving.enter_context(lane.gate.serving())
            return True

        lane.train = sink
        lane.guard = guard
        with pytest.raises(ValueError if blocked else RuntimeError) as stopped:
            cycle.run(observe, lane.arrive)
        if not blocked:
            assert stopped.value is fault

    work = cycle.work
    gate = lane.gate.snapshot()
    paid = 8 if blocked else 9
    assert observed == list(range(1, 10))
    assert work.terminal and work.decisions == (19 if blocked else 18)
    assert work.deferrals == (2 if blocked else 0)
    assert gate.deferrals == ((("serving_active", 2),) if blocked else ())
    assert not gate.training_active
    assert gate.admitted_updates == work.admitted == work.sink_attempted == paid
    assert work.restoration == RestorationWork(paid, paid * 8, paid * 192, paid, 8)
    assert work.sink_returned == work.completed == lane.budget.updates_completed == 8
    assert tuple(row.update_number for row in work.applied) == tuple(range(1, 9))
    ninth = work.timings[8]
    assert ninth.label_wake_ns is not None
    if blocked:
        assert ninth.first_deferred_reason == ninth.second_deferred_reason == "serving_active"
        assert ninth.first_poll_return_ns is not None and ninth.second_poll_return_ns is not None
    else:
        assert ninth.first_poll_return_ns is None and ninth.deferred_wake_ns is None
    assert work.timings[9:] == (PacketTiming(),) * 503
    guards = cycle.guards
    assert guards == GuardWork(1, 1, (True,), tuple(checked), None)

    with pytest.raises(RuntimeError, match="consumed"):
        cycle.run(observe, lane.arrive)
    assert cycle.work == work and cycle.guards == guards
    assert lane.gate.snapshot() == gate and lane.budget.updates_completed == 8
