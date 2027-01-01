"""Independent scripted boundaries. No reader, native model, sampler, wait or arm loop."""

from dataclasses import replace
import gc
import json
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from scripts import long_feedback_writer as w
from src.core.learner_ports import TrainingDiagnostic
from src.core.promotion_guard import PromotionEvidence, PromotionGuardReport
from src.core.serving_ports import PromotionReceipt


class Clock:
    time = 0

    def now(self):
        return self.time

    def wait(self, stop, ns):
        assert not stop.is_set() and ns > 0
        self.time += ns


class Literal:
    def __init__(self, state=0):
        self.state = state

    def fork(self):
        return Literal(self.state)

    def snapshot_state(self):
        return self.state

    def restore_state(self, state):
        self.state = state

    def predict(self, x):
        return np.full((len(x), 1), 0.5)

    def train_batch(self, features, targets):
        assert features.shape == (4096, 2)
        assert targets.shape == (4096, 1)
        assert np.array_equal(
            features.reshape(-1, 4, 2), np.broadcast_to(w.axes(0.82), (1024, 4, 2))
        )
        assert np.array_equal(targets.reshape(-1, 4), np.broadcast_to([0, 1, 0, 1], (1024, 4)))
        self.state += 1
        return TrainingDiagnostic("script", 0.0)


@pytest.fixture
def make(monkeypatch):
    monkeypatch.setattr(w.pilot, "new_source", Literal)
    monkeypatch.setattr(w, "_controller", lambda *a, **k: None)

    def attach(session, memory):
        session.process_rss_sampler = memory

    monkeypatch.setattr(w.ToyBudgetSession, "attach_memory", attach)

    def build(deadline=w.PAIR_WALL):
        memory = SimpleNamespace(start_bytes=None, sample=lambda: 1)
        return w.Writer({"name": "adverse"}, memory, deadline, Clock())

    return build


def test_preparation_and_nonrecoverable_boundaries(make):
    with pytest.raises(ValueError, match="deadline"):
        make(w.PAIR_WALL + 1)
    short = make(w.SECOND)
    with pytest.raises(RuntimeError, match="insufficient"):
        short.prepare()
    with pytest.raises(RuntimeError, match="prepared"):
        short._writer()
    a = make()
    assert a.prepare() == 100 * w.MS
    assert a.row["schedule"]["count"] == 32_000
    with pytest.raises(RuntimeError, match="already"):
        a.prepare()
    a.memory.sample = lambda: w.RSS + 1
    with pytest.raises(RuntimeError, match="RSS"):
        a._growth(0)
    a.failed.set()
    with pytest.raises(RuntimeError, match="reader"):
        a._check()


def test_labels_are_compact_and_clean_is_independent():
    for index, labels in (
        (11, [1, 1, 0, 1]),
        (17, [0, 1, 1, 0]),
        (22, [0, 1, 1, 0]),
        (512, [0, 1, 0, 1]),
    ):
        packet = w.SCHEDULE.packets[index - 1]
        assert w._labels(packet, True) == labels
        assert w._labels(packet, False) == [0, 1, 0, 1]


@pytest.mark.parametrize("denials", [0, 1, 2])
def test_poll_identity_deferred_clock_and_paid_rows(make, monkeypatch, denials):
    a = make()
    a.prepare()
    packet = w.SCHEDULE.packets[0]
    # Script the reason only. No serving request or gate contention.
    reasons = iter(["serving_active"] * denials)
    monkeypatch.setattr(a.gate, "_reason", lambda: next(reasons, None))
    if denials == 2:
        with pytest.raises(RuntimeError, match="still deferred"):
            a._packet(packet)
    else:
        a._packet(packet)
    a.retain_writer()
    (row,) = a.row["packets"]
    assert row["labels"] == [0, 1, 0, 1]
    assert len(row["decisions"]) == 2 + int(denials > 0)
    assert a.row["train_calls"] == w._train_counts(int(denials < 2), int(denials < 2))
    assert len(a.row["native"]) == int(denials < 2)
    assert a.row["progress"]["decisions_attempted"] == len(row["decisions"])
    assert a.row["sharing"]["admitted_updates"] == int(denials < 2)
    if denials < 2:
        (update,) = a.runtime.applied_updates
        assert update.arrived_at == packet.label_tick
        assert update.applied_at == (packet.deferred_tick if denials else packet.label_tick)
    json.dumps(a.row, allow_nan=False)


def test_failed_update_keeps_uncertain_charge(make, monkeypatch):
    a = make()
    a.prepare()

    def fail(self, features, targets):
        raise ArithmeticError("invented failure")

    monkeypatch.setattr(Literal, "train_batch", fail)
    with pytest.raises(ArithmeticError, match="invented failure"):
        a._packet(w.SCHEDULE.packets[0])
    a.retain_writer()
    assert a.row["train_calls"] == w._train_counts(1, 0)
    assert a.row["native"][0]["completed"] is False
    assert a.row["phases"][-1]["returned"] is False
    assert "poll" not in a.row["packets"][0]["decisions"][-1]
    assert a.row["updates"] == 0


def test_terminal_reason_spends_one_decision_and_no_wake(make, monkeypatch):
    a = make()
    a.prepare()
    monkeypatch.setattr(a.gate, "_reason", lambda: "paused")
    with pytest.raises(ValueError, match="admission refusal"):
        a._packet(w.SCHEDULE.packets[0])
    a.retain_writer()
    assert len(a.row["packets"][0]["decisions"]) == 2
    assert a.row["progress"]["wake_admissions"] == 0
    assert a.row["train_calls"] == w._train_counts()


def test_reject_wrong_geometry_before_charge():
    counts = w._train_counts()
    learner = w._PaidLearner(Literal(), counts)
    with pytest.raises(ValueError, match="geometry"):
        learner.train_batch(w.axes(0.82), np.zeros((4, 1)))
    assert counts == w._train_counts()


def test_paid_but_forged_receipt_stops_before_guard(make, monkeypatch):
    a = make()
    a.prepare()
    original = a.shared.train_action

    def forged(action):
        poll = original(action)
        return replace(poll, action_id="wait") if action == "wake1" else poll

    monkeypatch.setattr(a.shared, "train_action", forged)
    with pytest.raises(ValueError, match="unreconciled"):
        a._packet(w.SCHEDULE.packets[0])
    assert a.row["train_calls"] == w._train_counts(1, 1)
    assert not a.row["guards"]


class Tickets:
    def __init__(self, a, accept):
        self.arm, self.accept = a, accept
        self.events = []
        self.state = self.generation = 0

    def prepare(self, runtime, new, old, *, now, training_ids):
        a = self.arm
        a.row["guard_calls"] = dict(attempted=4, returned=4)
        evidence = PromotionEvidence(0.5, 0.8 if self.accept else 0.1, 0.8, 0.8, 0.0, 1, True, True)
        report = PromotionGuardReport(
            w.POLICY,
            w.BASE,
            w.NEW,
            (len(training_ids), 0, 0),
            w._digest(0),
            w._digest(1),
            new.task_id,
            old.task_id,
            new.sample_keys,
            old.sample_keys,
            (now, now),
            tuple(sorted(training_ids)),
            now,
            evidence,
            w.decide_promotion(w.POLICY, evidence),
        )
        if not self.accept:
            raise w.PromotionRejected(report)
        return SimpleNamespace(report=report)

    def discard(self, ticket):
        self.events.append("discard")

    def commit(self, runtime, ticket):
        self.events.append("commit")
        self.state = self.generation = 1
        return PromotionReceipt(1, w.BASE, w.NEW)

    def rollback(self, receipt):
        assert receipt is self.arm.publication
        self.events.append("rollback")
        self.state, self.generation = 0, 2
        return 2

    def serving_snapshot(self):
        return SimpleNamespace(
            model_state=self.state,
            generation=self.generation,
            actor_version=w.NEW if self.state else w.BASE,
        )


def guard(a, index, accept=True):
    packet = w.SCHEDULE.packets[index - 1]
    a.clock.advance_to(packet.label_tick)
    a.budget.updates_completed = index
    a.controller = a.actor = Tickets(a, accept)
    a.runtime = SimpleNamespace(candidate_snapshot=lambda: SimpleNamespace(state=1))
    return packet


@pytest.mark.parametrize(
    "index,accept,events",
    [(8, True, ["discard"]), (512, False, []), (512, True, ["commit", "rollback"])],
)
def test_ticket_scope_and_refusal(make, index, accept, events):
    a = make()
    a.prepare()
    a._promotion(guard(a, index, accept))
    if index == 512:
        a._finish()
        assert a.pace.now() == a.origin + w.SCHEDULE.tail_ns
        assert a.states["final"] == 0
        assert a.states["deployed"] == int(accept)
        assert a.states["candidate"] == 1
        assert ("rollback_generation" in a.row) is accept
    assert a.controller.events == events
    assert (a.publication is not None) == ("commit" in events)


@pytest.mark.parametrize(
    "fault", ["deadline", "mutation", "wrong_generation", "late_rollback", "stale"]
)
def test_publication_boundaries(make, fault):
    a = make()
    a.prepare()
    packet = guard(a, 512)
    if fault == "deadline":
        a.pace.time = a.origin + w.SCHEDULE.publish_by_ns
        with pytest.raises(RuntimeError, match="publication"):
            a._promotion(packet)
        assert not a.controller.events
    elif fault == "mutation":
        a.runtime.candidate_snapshot = lambda: SimpleNamespace(state=2)
        with pytest.raises(ValueError, match="digest"):
            a._promotion(packet)
        assert not a.controller.events
    elif fault == "stale":
        a.budget.updates_completed -= 1
        with pytest.raises(ValueError, match="prefix"):
            a._promotion(packet)
    else:
        a._promotion(packet)
        if fault == "wrong_generation":
            a.controller.generation = 2
            with pytest.raises(ValueError, match="generation"):
                a._finish()
        else:
            a.pace.time = a.origin + w.SCHEDULE.rollback_ns
            with pytest.raises(RuntimeError, match="rollback"):
                a._finish()
        assert a.controller.events == ["commit"]


def test_guard_identity_before_any_publication(make):
    a = make()
    a.prepare()
    packet = guard(a, 512)
    issue = a.controller.prepare

    def forged(*args, **kwargs):
        ticket = issue(*args, **kwargs)
        ticket.report = replace(ticket.report, label_arrivals=(0, 0))
        return ticket

    a.controller.prepare = forged
    with pytest.raises(ValueError, match="guard evidence"):
        a._promotion(packet)
    assert not a.controller.events
    assert a.row["guards"][0]["report"]["label_arrivals"] == (0, 0)


def test_handoff_releases_runtime_and_preserves_live(make, monkeypatch):
    a = make()
    a.prepare()
    with pytest.raises(RuntimeError, match="reader"):
        a.reconcile_writer()
    with pytest.raises(RuntimeError, match="reconciled"):
        a.detach_endpoints()
    # Reconcile one ordinary helper receipt against its literal local costs.
    # Keep the declared schedule intact and never enter the writer loop.
    a._packet(w.SCHEDULE.packets[0])
    monkeypatch.setattr(w, "PACKETS", 1)
    monkeypatch.setattr(w, "COSTS", replace(w.COSTS, ordinary_decisions=2, guards=0, guard_calls=0))
    a._finished = True
    a.row.update(joined=True, live_worker=False, prediction_calls={"live": {"attempted": 7}})
    a.reconcile_writer()
    a.row["train_calls"]["returned_rows"] -= 1
    with pytest.raises(ValueError, match="unreconciled"):
        a.reconcile_writer()
    with pytest.raises(RuntimeError, match="reconciled"):
        a.detach_endpoints()
    a.row["train_calls"]["returned_rows"] += 1
    a.reconcile_writer()
    for name in w.ENDPOINTS[1:]:
        a._snapshot(name, 0)
    runtime = weakref.ref(a.runtime)
    handle = a.detach_endpoints()
    with pytest.raises(RuntimeError, match="reconciled"):
        a.detach_endpoints()
    del a
    gc.collect()
    assert runtime() is None
    x = np.concatenate((w.axes(0.64), w.axes(0.68)))
    with pytest.raises(ValueError, match="order"):
        handle.detached("candidate", x, "endpoint")
    with pytest.raises(ValueError, match="order"):
        handle.detached("initial", x[::-1], "endpoint")
    assert handle.publication is None
    for name in w.ENDPOINTS:
        assert handle.detached(name, x, "endpoint").shape == (8, 1)
    with pytest.raises(ValueError, match="order"):
        handle.detached("initial", x, "endpoint")
    handle.retain_writer()
    assert handle.row["prediction_calls"]["live"] == {"attempted": 7}
    assert handle.row["prediction_calls"]["endpoint"] == dict(
        rows_per_call=8, attempted=4, returned=4
    )
