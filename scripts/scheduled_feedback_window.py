"""One short scheduled-feedback pilot arm. The caller owns the pair and RSS monitor."""

from contextlib import contextmanager
from dataclasses import asdict
import json
from threading import Event, Thread
from time import perf_counter_ns
from typing import Any

import numpy as np

from src.adapters.native_wake_publication import POLICY
from src.adapters.numpy_learners import BackpropLearner
from src.adapters.promotion_rejection_demo import _controller, _digest
from src.app.actor_shadow import ActorShadowRuntime
from src.app.live_serving_measurement import NativeTimingObserver, ObservedLearner
from src.app.resource_sharing import ResourceSharedRuntime, ServingPriorityGate
from src.app.scheduled_serving import (
    ArrivalSchedule,
    ScheduledRead,
    ScheduledReader,
    ScheduledServingIncomplete,
)
from src.app.serving_promotion import PromotableActor, PromotionRejected
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.adaptation_action import AdaptationAction, AdaptationEnvelope, AdaptationPoll
from src.core.backprop_mlp import BackpropMLP
from src.core.experience import Experience, ExperiencePermissions, LabelArrival, LogicalClock
from src.core.promotion_guard import GuardBatch
from src.core.reference_controller import ReferenceObservation, ReferencePolicy, choose_reference
from src.core.resource_sharing import SharingLimits, TrainingPoll
from src.core.serving_ports import ServingConfiguration

MS = 1_000_000
SECOND = 1000 * MS
WALL = 150 * SECOND
RSS = 256 * 1024**2
PACKETS, GUARD_EVERY = 128, 8
SLOTS, PERIOD = 3000, 20 * MS
REFERENCE = ReferencePolicy("periodic", period=2)
BASE, NEW = "pilot-base", "pilot-new"
Row = dict[str, Any]


class Pace:
    now = staticmethod(perf_counter_ns)

    @staticmethod
    def wait(stop, ns):
        stop.wait(ns / SECOND)


def new_source():
    model = BackpropMLP(2, 4, seed=855)
    model.weight_input_hidden[:] = [[1, -1, 0, 0], [0, 0, 1, -1]]
    model.weight_hidden_output[:, 0] = [0.125, -0.125, 0, 0]
    return BackpropLearner(model, learning_rate=0.15)


def axes(x):
    return np.array([[-x, 0.0], [x, 0.0], [0.0, -x], [0.0, x]])


def labels(index, adverse):
    y = np.array([[0.0], [1.0], [0.0], [1.0]])
    if adverse and 17 <= index <= 48:
        y[2:] = 1 - y[2:]
    elif adverse and index % 11 == 0:
        y[0] = 1.0
    return y


def _guard(task, now):
    start = 0 if task == "old" else 2
    return GuardBatch(
        task,
        ((task, "minus"), (task, "plus")),
        now,
        axes(0.73)[start : start + 2],
        np.array([[0.0], [1.0]]),
        "inner_guard",
    )


class _GuardModel:
    """Count the evaluator's two-row calls, including failures inside prepare.

    The same builder can issue a serving model. Four-row live reads have their
    own worker ledger and never write to this writer-owned counter.
    """

    def __init__(self, learner, calls):
        self.learner = learner
        self.calls = calls

    def fork(self):
        return _GuardModel(self.learner.fork(), self.calls)

    def snapshot_state(self):
        return self.learner.snapshot_state()

    def restore_state(self, state):
        self.learner.restore_state(state)

    def predict(self, x):
        if len(x) == 2:
            self.calls["attempted"] += 1
            result = self.learner.predict(x)
            self.calls["returned"] += 1
            return result
        return self.learner.predict(x)


class Arm:
    def __init__(self, row, memory, deadline, pace):
        self.row, self.memory, self.deadline, self.pace = row, memory, deadline, pace
        row.update(
            packets=[],
            guards=[],
            reads=[],
            phases=[],
            growth=[],
            guard_calls=dict(attempted=0, returned=0),
        )
        self.clock = LogicalClock()
        self.budget = ToyBudgetSession(
            ToyExecutionBudget(
                max_training_updates=PACKETS,
                max_process_rss_bytes=RSS,
                max_wall_seconds=(deadline - pace.now()) / SECOND,
            ),
            lambda: pace.now() / SECOND,
        )
        self.budget.attach_memory(memory)
        self.source = new_source()
        self.states = {"initial": self.source.snapshot_state()}
        self.actor = PromotableActor(
            self.source,
            version=BASE,
            configuration=ServingConfiguration(1, 1),
            feature_digest=_digest,
            metadata={"scope": "scheduled_feedback"},
        )
        self.observer = NativeTimingObserver(clock=pace.now)
        self.runtime = ActorShadowRuntime(
            ObservedLearner(self.source, self.observer),
            actor_version=BASE,
            candidate_version=NEW,
            clock=self.clock,
            budget=self.budget,
            actor=self.actor,
            max_experiences=PACKETS,
            max_consolidations=0,
        )
        self.gate = ServingPriorityGate(
            SharingLimits(1, PACKETS, 1), resource_available=lambda: True
        )
        self.shared = ResourceSharedRuntime(
            self.runtime,
            self.gate,
            action_envelope=AdaptationEnvelope(
                (AdaptationAction("wait"), AdaptationAction("wake1", 1)), PACKETS * 3, PACKETS
            ),
        )
        builder: Any = _GuardModel(self.source, row["guard_calls"])
        self.controller = _controller(self.actor, builder, policy_override=POLICY)
        self.query = axes(0.59)
        self.failed = Event()
        self.expected: dict[str, np.ndarray] = {}
        self.publication = None
        self.reader_result: Row = {}
        self.reads: tuple[ScheduledRead, ...] = ()

    @contextmanager
    def phase(self, name):
        item = dict(name=name, start_ns=self.pace.now(), returned=False)
        self.row["phases"].append(item)
        try:
            yield item
            item["returned"] = True
        except Exception as error:
            item["error"] = type(error).__name__
            raise
        finally:
            item["end_ns"] = self.pace.now()

    def detached(self, name, x, role):
        with self.phase(role) as item:
            item.update(snapshot=name, rows=len(x), attempted=False, predicted=False)
            self.budget.before_final()
            reader = self.source.fork()
            state = self.states[name]
            pin = _digest(state)
            reader.restore_state(state)
            item["attempted"] = True
            prediction = reader.predict(x.copy())
            item["predicted"] = True
            if (
                _digest(reader.snapshot_state()) != pin
                or _digest(state) != pin
                or prediction.shape != (len(x), 1)
                or prediction.dtype != np.float64
                or not np.all((0 <= prediction) & (prediction <= 1))
            ):
                raise ValueError("invalid detached prediction")
            return prediction.copy()

    def _serve(self):
        def verify(index, response):
            expected = self.expected.get(response.actor_version)
            return expected is not None and np.array_equal(response.prediction, expected)

        self.reader_result["started_ns"] = self.pace.now()
        try:
            self.reads = self.reader.run(self.shared, self.query, verify=verify)
        except BaseException as exc:
            if isinstance(exc, ScheduledServingIncomplete):
                self.reads = exc.reads
            self.reader_result["error"] = type(exc.__cause__ or exc).__name__
            self.failed.set()
        finally:
            self.reader_result["ended_ns"] = self.pace.now()

    def _check(self):
        self.budget.before_final()
        if self.failed.is_set() or self.pace.now() >= self.origin + 64 * SECOND:
            raise RuntimeError("reader failure or cooperative arm limit")

    def _until(self, due):
        self._check()
        remaining = due - self.pace.now()
        if remaining > 0:
            self.pace.wait(self.failed, remaining)
        self._check()
        if self.pace.now() < due:
            raise RuntimeError("premature writer wake")

    def _growth(self, index):
        rss = self.memory.sample()
        if rss is None or rss > RSS:
            raise RuntimeError("RSS observation refused")
        self.row["growth"].append(
            dict(
                packet=index,
                at_ns=self.pace.now(),
                rss_bytes=rss,
                applied=len(self.runtime.applied_updates),
                native=len(self.observer.calls),
                decisions=self.shared.adaptation_snapshot().progress.decisions_attempted,
            )
        )

    def _act(self, row, tick, ready):
        observation = ReferenceObservation(
            tick,
            PACKETS * 3 - self.shared.adaptation_snapshot().progress.decisions_attempted,
            ready,
            PACKETS - self.budget.updates_completed,
            BASE,
        )
        choice = choose_reference(REFERENCE, observation)
        action = dict(observation=asdict(observation), choice=asdict(choice))
        row["decisions"].append(action)
        if choice.action_id != ("wake1" if ready else "wait"):
            raise ValueError("unexpected periodic decision")
        with self.phase("decision"):
            poll = self.shared.train_action(choice.action_id)
        action["poll"] = asdict(poll)
        deferred = poll.training.deferred_reason
        if deferred is not None and (not ready or deferred != "serving_active"):
            raise ValueError("unexpected admission refusal")
        applied = self.runtime.applied_updates
        expected_count = row["index"] - 1 + int(ready and deferred is None)
        training = TrainingPoll(applied[-1:] if ready and deferred is None else (), deferred)
        progress = self.shared.adaptation_snapshot().progress
        if (
            len(applied) != expected_count
            or self.budget.updates_completed != expected_count
            or type(poll) is not AdaptationPoll
            or json.dumps(action["poll"], allow_nan=False)
            != json.dumps(
                asdict(AdaptationPoll(choice.action_id, ready, training, progress)), allow_nan=False
            )
        ):
            raise ValueError("unreconciled decision or work")
        if training.updates:
            (update,) = training.updates
            if (
                update.actor_version,
                update.learner_version,
                update.episode_id,
                update.sample_id,
                update.event_id,
                update.observed_at,
                update.arrived_at,
                update.applied_at,
                update.update_number,
            ) != (
                BASE,
                NEW,
                "pilot",
                f"packet-{expected_count}",
                f"label-{expected_count}",
                row["observed"],
                row["arrived"],
                tick,
                expected_count,
            ):
                raise ValueError("update identity or clock mismatch")
        self._check()
        return deferred

    def _packet(self, index):
        observed = (index - 1) * 16
        arrived = observed + (2, 4, 6)[(index - 1) % 3]
        first = self.origin + 80 * MS
        y = labels(index, self.row["name"] == "adverse")
        row = dict(
            index=index, observed=observed, arrived=arrived, labels=y[:, 0].tolist(), decisions=[]
        )
        self.row["packets"].append(row)
        self._until(first + observed * 25 * MS)
        with self.phase("observe"):
            self.clock.advance_to(observed)
            self.runtime.record_experience(
                Experience(
                    f"packet-{index}",
                    "pilot",
                    observed,
                    BASE,
                    axes(0.82),
                    "train",
                    ExperiencePermissions(training=True),
                )
            )
        self._act(row, observed, 0)
        self._until(first + arrived * 25 * MS)
        with self.phase("label"):
            self.clock.advance_to(arrived)
            self.runtime.record_label(
                LabelArrival(f"label-{index}", f"packet-{index}", "pilot", arrived, BASE, y)
            )
        self.observer.begin_block(index)
        if self._act(row, arrived, 1):
            later = arrived + 4
            self._until(first + later * 25 * MS)
            self.clock.advance_to(later)
            if self._act(row, later, 1):
                raise RuntimeError("packet still deferred at last opportunity")

    def _promotion(self, index):
        tick = self.clock.now()
        row = dict(packet=index, tick=tick, decision="attempted")
        self.row["guards"].append(row)
        with self.phase("guard") as phase:
            phase["packet"] = index
            try:
                ticket = self.controller.prepare(
                    self.runtime,
                    _guard("new", tick),
                    _guard("old", tick),
                    now=tick,
                    training_ids=frozenset(("pilot", f"packet-{n}") for n in range(1, index + 1)),
                )
            except PromotionRejected as refusal:
                row.update(decision="rejected", report=asdict(refusal.report))
                return
        row.update(decision="accepted", report=asdict(ticket.report))
        self._check()
        if index != PACKETS:
            with self.phase("discard"):
                self.controller.discard(ticket)
            row["discarded"] = True
            return
        self._snapshot("candidate", self.runtime.candidate_snapshot().state)
        self.expected[NEW] = self.detached("candidate", self.query, "fingerprint")
        self._check()
        with self.phase("commit"):
            self.publication = self.controller.commit(self.runtime, ticket)
        self.row["publication"] = asdict(self.publication)
        if (
            self.publication.previous_version,
            self.publication.actor_version,
            self.publication.generation,
        ) != (BASE, NEW, 1):
            raise ValueError("publication receipt differs")

    def _snapshot(self, name, state):
        self.states[name] = state
        self.row["digests"][name] = _digest(state)

    def _writer(self):
        for index in range(1, PACKETS + 1):
            self._packet(index)
            if index % GUARD_EVERY == 0:
                self._promotion(index)
                self._growth(index)
        if self.publication is None:
            self._snapshot("candidate", self.runtime.candidate_snapshot().state)
        deployed = self.actor.serving_snapshot()
        self._snapshot("deployed", deployed.model_state)
        expected = "candidate" if self.publication is not None else "initial"
        if (
            deployed.generation != int(self.publication is not None)
            or deployed.actor_version != (NEW if self.publication is not None else BASE)
            or _digest(deployed.model_state) != self.row["digests"][expected]
        ):
            raise ValueError("unverified deployed generation")
        if self.pace.now() >= self.origin + 55 * SECOND:
            raise RuntimeError("writer missed the rollback window")
        self._until(self.origin + 55 * SECOND)
        if self.publication is not None:
            with self.phase("rollback"):
                generation = self.controller.rollback(self.publication)
            self.row["rollback_generation"] = generation
            if generation != 2:
                raise ValueError("rollback generation differs")
        final = self.actor.serving_snapshot()
        self._snapshot("final", final.model_state)
        if (
            final.actor_version != BASE
            or final.generation != 2 * int(self.publication is not None)
            or _digest(final.model_state) != self.row["digests"]["initial"]
        ):
            raise ValueError("final actor differs from original")
        self._until(self.origin + 61 * SECOND)

    def execute(self):
        self.row["digests"] = dict(initial=_digest(self.states["initial"]))
        self.row["publication"] = None
        self._growth(0)
        self.expected[BASE] = self.detached("initial", self.query, "fingerprint")
        self.origin = self.pace.now() + 100 * MS
        schedule = ArrivalSchedule(self.origin, PERIOD, SLOTS, 40 * MS, self.origin + 64 * SECOND)
        self.row["schedule"] = asdict(schedule)
        self.reader = ScheduledReader(schedule, clock=self.pace.now, wait=self.pace.wait)
        worker = Thread(target=self._serve, name="pilot-reader", daemon=True)
        worker.start()
        failed = True
        try:
            self._writer()
            failed = False
        finally:
            limit = min(self.deadline, self.origin + 66 * SECOND)
            if failed:
                self.reader.cancel()
                limit = min(limit, self.pace.now() + 2 * SECOND)
            worker.join(timeout=max(0, limit - self.pace.now()) / SECOND)
            self.row["live_worker"] = worker.is_alive()
            self.row["joined"] = not self.row["live_worker"]
            self.row["join_by_ns"] = limit
            self.row["join_return_ns"] = self.pace.now()
            if self.row["live_worker"]:
                self.reader.cancel()
                self.row["unreturned_work_unknown"] = True
            else:
                self.row["reader"] = self.reader_result
                self.row["reads"] = [asdict(r) for r in self.reads]
        if (
            self.row["live_worker"]
            or self.failed.is_set()
            or len(self.reads) != SLOTS
            or self.row["join_return_ns"] >= limit
        ):
            raise RuntimeError("incomplete scheduled reader")
        self._growth(PACKETS)
        self._reconcile()
        self.row["latency"] = asdict(self.reader.summarize(self.observer.calls))

    def _reconcile(self):
        p = self.shared.adaptation_snapshot().progress
        gate = self.gate.snapshot()
        deferrals = sum(
            d["poll"]["training"]["deferred_reason"] is not None
            for row in self.row["packets"]
            for d in row["decisions"]
        )
        decisions = 2 * PACKETS + deferrals
        calls = self.observer.calls
        if (
            p.decisions_attempted != decisions
            or p.decisions_returned != decisions
            or p.unreturned_work_unknown
            or p.decisions_refused
            or gate.active_serving_requests
            or gate.training_active
            or dict(gate.deferrals) != ({"serving_active": deferrals} if deferrals else {})
            or {
                p.native_attempts,
                p.native_completions,
                p.poll_updates_returned,
                p.wake_admissions,
                gate.admitted_updates,
                self.budget.updates_completed,
                len(calls),
            }
            != {PACKETS}
            or any(not c.completed or c.block != i for i, c in enumerate(calls, 1))
            or self.row["guard_calls"]
            != dict(attempted=4 * len(self.row["guards"]), returned=4 * len(self.row["guards"]))
            or _digest(self.source.snapshot_state()) != self.row["digests"]["initial"]
        ):
            raise ValueError("unreconciled pilot work")
        if self.publication is None:
            if any(r.actor_version != BASE for r in self.reads):
                raise ValueError("unpublished actor observed")
        else:
            commit, rollback = (
                p for p in self.row["phases"] if p["name"] in ("commit", "rollback")
            )
            before = during = after = 0
            for r in self.reads:
                if r.end_ns is None:
                    raise ValueError("missing read end time")
                if r.end_ns <= commit["start_ns"]:
                    before += 1
                    expected = BASE
                elif r.start_ns >= rollback["end_ns"]:
                    after += 1
                    expected = BASE
                elif r.start_ns >= commit["end_ns"] and r.end_ns <= rollback["start_ns"]:
                    during += 1
                    expected = NEW
                else:
                    continue
                if r.actor_version != expected:
                    raise ValueError("actor version inconsistent with publication interval")
            self.row["stable_reads"] = dict(before=before, during=during, after=after)
            if min(before, during, after) == 0:
                raise ValueError("missing prepublication, deployment or rollback service")

    def retain(self):
        self.row.update(
            progress=asdict(self.shared.adaptation_snapshot().progress),
            sharing=asdict(self.gate.snapshot()),
            updates=self.budget.updates_completed,
            native=[asdict(call) for call in self.observer.calls],
            active_writer_ns=sum(
                p["end_ns"] - p["start_ns"] for p in self.row["phases"] if p["name"] != "endpoint"
            ),
            endpoint_ns=sum(
                p["end_ns"] - p["start_ns"] for p in self.row["phases"] if p["name"] == "endpoint"
            ),
        )
        if not self.row.get("live_worker"):
            self.row["unattempted_reads"] = SLOTS - len(self.reads)
            self.row["service_ns"] = sum(
                r.end_ns - r.start_ns for r in self.reads if r.end_ns is not None
            )
        # Counts refer to calls submitted and calls returned, including invalid
        # predictions. An unjoined reader leaves live work explicitly unknown.
        ledger: Row = {}
        for name, count in (("fingerprint", 4), ("endpoint", 8)):
            selected = [p for p in self.row["phases"] if p["name"] == name]
            ledger[name] = dict(
                rows_per_call=count,
                attempted=sum(bool(p.get("attempted")) for p in selected),
                returned=sum(bool(p.get("predicted")) for p in selected),
            )
        ledger["guard"] = dict(rows_per_call=2, **self.row["guard_calls"])
        ledger["live"] = (
            dict(rows_per_call=4, attempted=None, returned=None)
            if self.row.get("live_worker")
            else dict(
                rows_per_call=4,
                attempted=len(self.reads),
                returned=sum(r.returned for r in self.reads),
            )
        )
        self.row["prediction_calls"] = ledger
