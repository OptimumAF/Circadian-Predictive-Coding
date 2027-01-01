"""Bounded delayed TRAIN owner for the longer schedule.

The caller owns the segmented reader, origin handoff, pair deadline and sampler.
Only use detached readouts after both reader joins. No admission, CLI or retries.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass
import json
from threading import Event
from typing import Any

import numpy as np

from scripts import scheduled_feedback_window as pilot
from scripts.long_feedback_schedule import SCHEDULE, MS, SECOND, Packet, validate_schedule
from src.adapters.native_wake_publication import POLICY
from src.adapters.promotion_rejection_demo import _controller, _digest
from src.app.actor_shadow import ActorShadowRuntime
from src.app.live_serving_measurement import NativeTimingObserver, ObservedLearner
from src.app.resource_sharing import ResourceSharedRuntime, ServingPriorityGate
from src.app.serving_promotion import PromotableActor, PromotionRejected
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.adaptation_action import (
    AdaptationAction,
    AdaptationEnvelope,
    AdaptationPoll,
    AdaptationProgress,
)
from src.core.experience import Experience, ExperiencePermissions, LabelArrival, LogicalClock
from src.core.promotion_guard import decide_promotion
from src.core.reference_controller import ReferenceObservation, choose_reference
from src.core.resource_sharing import SharingLimits, TrainingPoll
from src.core.serving_ports import ServingConfiguration


BASE, NEW, RSS, Pace, axes = pilot.BASE, pilot.NEW, pilot.RSS, pilot.Pace, pilot.axes
Row = dict[str, Any]
PACKETS = len(SCHEDULE.packets)
BATCH_ROWS = 4 * SCHEDULE.repeats
PAIR_WALL = 700 * SECOND
ENDPOINTS = ("initial", "candidate", "deployed", "final")
COSTS = SCHEDULE.costs


def _labels(packet: Packet, adverse: bool):
    """A compact local plan. Apply the declared inversion before tiling the rows."""
    labels = [0.0, 1.0, 0.0, 1.0]
    if adverse and packet.flip_new:
        labels[2:] = [1.0, 0.0]
    elif adverse and packet.flip_old:
        labels[0] = 1.0
    return labels


def _train_counts(attempted: int = 0, returned: int = 0) -> Row:
    return dict(
        rows_per_call=BATCH_ROWS,
        attempted=attempted,
        returned=returned,
        attempted_rows=BATCH_ROWS * attempted,
        returned_rows=BATCH_ROWS * returned,
    )


def _progress(attempts, count):
    return AdaptationProgress(
        decisions_attempted=attempts,
        decisions_returned=attempts,
        wake_admissions=count,
        native_attempts=count,
        native_completions=count,
        poll_updates_returned=count,
    )


class _PaidLearner:
    """Charge the actual TRAIN boundary outside the existing native-only timer."""

    def __init__(self, learner, counts):
        self.learner, self.counts = learner, counts

    def fork(self):
        return _PaidLearner(self.learner.fork(), self.counts)

    def train_batch(self, features, targets):
        if (
            features.shape != (BATCH_ROWS, 2)
            or targets.shape != (BATCH_ROWS, 1)
            or features.dtype != np.float64
            or targets.dtype != np.float64
            or self.counts["attempted"] >= PACKETS
        ):
            raise ValueError("unexpected TRAIN geometry or count")
        self.counts["attempted"] += 1
        self.counts["attempted_rows"] += len(features)
        diagnostic = self.learner.train_batch(features, targets)
        self.counts["returned"] += 1
        self.counts["returned_rows"] += len(features)
        return diagnostic

    def snapshot_state(self):
        return self.learner.snapshot_state()

    def restore_state(self, state):
        self.learner.restore_state(state)

    def predict(self, features):
        return self.learner.predict(features)


def _retain_calls(row: Row) -> None:
    # The pair owns live counts, including uncertain calls on an unjoined reader.
    ledger = row.setdefault("prediction_calls", {})
    for name, count in (("fingerprint", 4), ("endpoint", 8)):
        phases = [p for p in row["phases"] if p["name"] == name]
        ledger[name] = dict(
            rows_per_call=count,
            attempted=sum(bool(p.get("attempted")) for p in phases),
            returned=sum(bool(p.get("predicted")) for p in phases),
        )
    ledger["guard"] = dict(rows_per_call=2, **row["guard_calls"])
    row["endpoint_ns"] = sum(
        p["end_ns"] - p["start_ns"] for p in row["phases"] if p["name"] == "endpoint"
    )


class _Trace:
    """Reuse unbound window methods, never a short-arm instance or its runner."""

    __slots__ = ()
    phase: Callable[..., AbstractContextManager[Row]] = pilot.Arm.phase
    _readout: Callable[..., np.ndarray] = pilot.Arm.detached


@dataclass(slots=True)
class EndpointHandle(_Trace):
    """No runtime, inbox, actor, gate or callback closing over a writer."""

    row: Row
    source: Any
    states: Row
    deadline: int
    pace: Any
    budget: Any
    _next: int = 0

    @property
    def publication(self):
        return self.row["publication"]

    def detached(self, name, x, role):
        if (
            role != "endpoint"
            or self._next not in range(len(ENDPOINTS))
            or name != ENDPOINTS[self._next]
            or type(x) is not np.ndarray
            or x.dtype != np.float64
            or not np.array_equal(x, np.concatenate((axes(0.64), axes(0.68))))
            or _digest(self.states[name]) != self.row["digests"][name]
            or self.pace.now() >= self.deadline
        ):
            raise ValueError("endpoint order, input, state or deadline differs")
        # Charge an attempt only once, even if the original prediction raises.
        next_index, self._next = self._next + 1, -1
        result = self._readout(name, x, role)
        if self.pace.now() >= self.deadline:
            raise RuntimeError("endpoint exceeded pair deadline")
        self._next = next_index
        return result

    def retain_writer(self):
        _retain_calls(self.row)


class Writer(_Trace):
    """Own exactly one writer. The caller starts and joins the only reader."""

    # These short-window methods depend only on the common clocks and row fields.
    _snapshot: Callable[..., None] = pilot.Arm._snapshot
    _growth: Callable[..., None] = pilot.Arm._growth
    _until: Callable[..., None] = pilot.Arm._until

    def __init__(self, row, memory, deadline, pace):
        costs = validate_schedule(SCHEDULE)
        if type(row.get("name")) is not str or row["name"] not in ("clean", "adverse"):
            raise ValueError("expected a named clean or adverse arm")
        if type(deadline) is not int or not 0 < deadline - pace.now() <= PAIR_WALL:
            raise ValueError("require bounded absolute pair deadline")
        self.adverse = row["name"] == "adverse"
        self.row, self.memory, self.deadline, self.pace = row, memory, deadline, pace
        row.update(
            packets=[],
            guards=[],
            digests={},
            publication=None,
            train_calls=_train_counts(),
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
        self.source = pilot.new_source()
        self.states = {"initial": self.source.snapshot_state()}
        self.actor = PromotableActor(
            self.source,
            version=BASE,
            configuration=ServingConfiguration(1, 1),
            feature_digest=_digest,
            metadata={"scope": "long_feedback"},
        )
        self.observer = NativeTimingObserver(clock=pace.now)
        self.runtime = ActorShadowRuntime(
            _PaidLearner(ObservedLearner(self.source, self.observer), row["train_calls"]),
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
                (AdaptationAction("wait"), AdaptationAction("wake1", 1)),
                costs.max_decisions,
                costs.native_updates,
            ),
        )
        builder: Any = pilot._GuardModel(self.source, row["guard_calls"])
        self.controller = _controller(self.actor, builder, policy_override=POLICY)
        self.query = axes(0.59)
        self.failed = Event()
        self.expected: dict[str, np.ndarray] = {}
        self.publication = None
        self.origin = 0
        self._started = False
        self._finished = False
        self._reconciled = False
        self._released = False
        self._deferrals = 0

    def prepare(self) -> int:
        if "initial" in self.row["digests"]:
            raise RuntimeError("writer already prepared")
        self.row["digests"]["initial"] = _digest(self.states["initial"])
        self._growth(0)
        self.expected[BASE] = self._readout("initial", self.query, "fingerprint")
        origin = self.pace.now() + 100 * MS
        if origin + SCHEDULE.join_by_ns > self.deadline:
            raise RuntimeError("insufficient pair time for reader join")
        self.origin = origin
        self.row["schedule"] = dict(
            origin_ns=self.origin,
            period_ns=SCHEDULE.period_ns,
            count=SCHEDULE.costs.scheduled_reads,
            response_budget_ns=SCHEDULE.response_budget_ns,
            stop_ns=self.origin + SCHEDULE.reader_stop_ns,
        )
        return self.origin

    def _check(self):
        self.budget.before_final()
        if self.failed.is_set() or self.pace.now() >= min(
            self.deadline, self.origin + SCHEDULE.reader_stop_ns
        ):
            raise RuntimeError("reader failure or cooperative arm limit")

    def _act(self, row, tick, ready):
        observation = ReferenceObservation(
            tick,
            COSTS.max_decisions - self.shared.adaptation_snapshot().progress.decisions_attempted,
            ready,
            PACKETS - self.budget.updates_completed,
            BASE,
        )
        choice = choose_reference(pilot.REFERENCE, observation)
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
        # A denied wake spends a decision only. Never infer paid native work
        # from the requested count or from the controller's own echo.
        progress = self.shared.adaptation_snapshot().progress
        attempted = 2 * (row["index"] - 1) + ready + 1 + self._deferrals
        self._deferrals += int(deferred is not None)
        if (
            progress != _progress(attempted, expected_count)
            or self.gate.snapshot().admitted_updates != expected_count
            or self.row["train_calls"] != _train_counts(expected_count, expected_count)
            or len(self.observer.calls) != expected_count
            or len(applied) != expected_count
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

    def _packet(self, packet: Packet):
        index = packet.number
        observed, arrived = packet.observation_tick, packet.label_tick
        labels = _labels(packet, self.adverse)
        row = dict(index=index, observed=observed, arrived=arrived, labels=labels, decisions=[])
        self.row["packets"].append(row)
        self._until(self.origin + SCHEDULE.writer_ns(observed))
        with self.phase("observe"):
            self.clock.advance_to(observed)
            self.runtime.record_experience(
                Experience(
                    f"packet-{index}",
                    "pilot",
                    observed,
                    BASE,
                    np.tile(axes(0.82), (SCHEDULE.repeats, 1)),
                    "train",
                    ExperiencePermissions(training=True),
                )
            )
        self._act(row, observed, 0)
        self._until(self.origin + SCHEDULE.writer_ns(arrived))
        with self.phase("label"):
            y = np.tile(np.array(labels, dtype=np.float64)[:, None], (SCHEDULE.repeats, 1))
            self.clock.advance_to(arrived)
            self.runtime.record_label(
                LabelArrival(f"label-{index}", f"packet-{index}", "pilot", arrived, BASE, y)
            )
        self.observer.begin_block(index)
        later = packet.later_opportunity(arrived, self._act(row, arrived, 1))
        if later is not None:
            self._until(self.origin + SCHEDULE.writer_ns(later))
            self.clock.advance_to(later)
            if self._act(row, later, 1):
                raise RuntimeError("packet still deferred at last opportunity")

    def _promotion(self, packet: Packet):
        index, tick = packet.number, self.clock.now()
        if not packet.guard_due or self.budget.updates_completed != index:
            raise ValueError("guard due only on its completed prefix")
        row = dict(packet=index, tick=tick, decision="attempted")
        self.row["guards"].append(row)
        ids = frozenset(("pilot", f"packet-{n}") for n in range(1, index + 1))
        with self.phase("guard") as phase:
            phase["packet"] = index
            new, old = pilot._guard("new", tick), pilot._guard("old", tick)
            try:
                ticket = self.controller.prepare(
                    self.runtime,
                    new,
                    old,
                    now=tick,
                    training_ids=ids,
                )
            except PromotionRejected as refusal:
                report, accepted = refusal.report, False
            else:
                report, accepted = ticket.report, True
        row.update(decision="accepted" if accepted else "rejected", report=asdict(report))
        paid = 4 * len(self.row["guards"])
        if (
            report.decision.accepted is not accepted
            or report.policy != POLICY
            or report.decision != decide_promotion(POLICY, report.evidence)
            or report.candidate_revision != (index, 0, 0)
            or (report.actor_version, report.learner_version) != (BASE, NEW)
            or (report.new_guard_task_id, report.old_guard_task_id) != ("new", "old")
            or (report.new_guard_keys, report.old_guard_keys) != (new.sample_keys, old.sample_keys)
            or report.label_arrivals != (tick, tick)
            or report.training_ids != tuple(sorted(ids))
            or report.actor_snapshot_digest != self.row["digests"]["initial"]
            or report.assessed_at != tick
            or self.row["guard_calls"] != dict(attempted=paid, returned=paid)
        ):
            raise ValueError("guard evidence disagrees with admitted work")
        self._check()
        if not accepted:
            return
        if not packet.publish_eligible:
            with self.phase("discard"):
                self.controller.discard(ticket)
            row["discarded"] = True
            return
        self._snapshot("candidate", self.runtime.candidate_snapshot().state)
        if self.row["digests"]["candidate"] != report.candidate_snapshot_digest:
            raise ValueError("candidate digest differs from final guard")
        self.expected[NEW] = self._readout("candidate", self.query, "fingerprint")
        self._check()
        by = self.origin + SCHEDULE.publish_by_ns
        with self.phase("commit") as phase:
            if phase["start_ns"] >= by:
                raise RuntimeError("missed publication admission")
            self.publication = self.controller.commit(self.runtime, ticket)
        self.row["publication"] = asdict(self.publication)
        if phase["end_ns"] > by:
            raise RuntimeError("late publication return")
        if (
            self.publication.previous_version,
            self.publication.actor_version,
            self.publication.generation,
        ) != (BASE, NEW, 1):
            raise ValueError("publication receipt differs")

    def _writer(self):
        if self._started or not self.origin:
            raise RuntimeError("one prepared writer is required")
        self._started = True
        for packet in SCHEDULE.packets:
            self._packet(packet)
            if packet.guard_due:
                self._promotion(packet)
                self._growth(packet.number)
        self._finish()
        self._finished = True

    def _finish(self):
        """Retain a refused candidate separately and allow only the original rollback."""
        if self.publication is None:
            self._snapshot("candidate", self.runtime.candidate_snapshot().state)
        if (
            self.row["guards"][-1]["report"]["candidate_snapshot_digest"]
            != self.row["digests"]["candidate"]
        ):
            raise ValueError("final revision differs from retained candidate")
        deployed = self.actor.serving_snapshot()
        self._snapshot("deployed", deployed.model_state)
        expected = "candidate" if self.publication is not None else "initial"
        if (
            deployed.generation != int(self.publication is not None)
            or deployed.actor_version != (NEW if self.publication is not None else BASE)
            or _digest(deployed.model_state) != self.row["digests"][expected]
        ):
            raise ValueError("unverified deployed generation")
        if self.pace.now() >= self.origin + SCHEDULE.rollback_ns:
            raise RuntimeError("writer missed the rollback window")
        self._until(self.origin + SCHEDULE.rollback_ns)
        if self.publication is not None:
            with self.phase("rollback") as phase:
                generation = self.controller.rollback(self.publication)
            self.row["rollback_generation"] = generation
            if (
                phase["start_ns"] < self.origin + SCHEDULE.rollback_ns
                or phase["end_ns"] >= self.origin + SCHEDULE.tail_ns
            ):
                raise RuntimeError("rollback missed its window")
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
        self._until(self.origin + SCHEDULE.tail_ns)

    def retain_writer(self):
        self.row.update(
            progress=asdict(self.shared.adaptation_snapshot().progress),
            sharing=asdict(self.gate.snapshot()),
            updates=self.budget.updates_completed,
            native=[asdict(call) for call in self.observer.calls],
            active_writer_ns=sum(
                p["end_ns"] - p["start_ns"] for p in self.row["phases"] if p["name"] != "endpoint"
            ),
        )
        _retain_calls(self.row)

    def reconcile_writer(self):
        """Confirm work after quiescence. Reader slots and stable versions are caller-owned."""
        self._reconciled = False
        if (
            not self._finished
            or self.failed.is_set()
            or self.row.get("joined") is not True
            or self.row.get("live_worker") is not False
        ):
            raise RuntimeError("writer and reader must finish before reconciliation")
        self.retain_writer()
        progress = self.shared.adaptation_snapshot().progress
        gate = self.gate.snapshot()
        calls = self.observer.calls
        counts = self.row["prediction_calls"]
        deferred = sum(
            d["poll"]["training"]["deferred_reason"] is not None
            for row in self.row["packets"]
            for d in row["decisions"]
        )
        decisions = COSTS.ordinary_decisions + deferred
        if (
            len(self.row["packets"]) != PACKETS
            or len(self.row["guards"]) != COSTS.guards
            or deferred != self._deferrals
            or decisions > COSTS.max_decisions
            or progress != _progress(decisions, PACKETS)
            or gate.active_serving_requests
            or gate.training_active
            or gate.paused
            or gate.admitted_updates != PACKETS
            or dict(gate.deferrals) != ({"serving_active": deferred} if deferred else {})
            or self.budget.updates_completed != PACKETS
            or len(self.runtime.applied_updates) != PACKETS
            or self.row["train_calls"] != _train_counts(PACKETS, PACKETS)
            or len(calls) != PACKETS
            or any(not c.completed or c.block != i for i, c in enumerate(calls, 1))
            or self.row["guard_calls"]
            != dict(attempted=COSTS.guard_calls, returned=COSTS.guard_calls)
            or counts["fingerprint"]
            != dict(
                rows_per_call=4,
                attempted=1 + int(self.publication is not None),
                returned=1 + int(self.publication is not None),
            )
            or _digest(self.source.snapshot_state()) != self.row["digests"]["initial"]
        ):
            raise ValueError("unreconciled updates, calls, source or admission")
        self._reconciled = True

    def detach_endpoints(self) -> EndpointHandle:
        if not self._reconciled or self._released or self.failed.is_set():
            raise RuntimeError("require one reconciled writer for endpoint handoff")
        self._released = True
        # The budget's clock closes over pace alone. Do not store a bound writer
        # method or retain the 48 MiB inbox behind the readout handle.
        return EndpointHandle(
            self.row, self.source, self.states.copy(), self.deadline, self.pace, self.budget
        )
