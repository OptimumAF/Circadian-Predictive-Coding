"""Compare one clean and one poisoned finite TRAIN stream under serving load."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields, is_dataclass
import json
from math import ceil
from pathlib import Path
from time import perf_counter, perf_counter_ns
from typing import Any

import numpy as np

from src.adapters.native_wake_publication import POLICY, _source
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
from src.core.promotion_guard import GuardBatch
from src.core.reference_controller import ReferenceObservation, ReferencePolicy, choose_reference
from src.core.resource_sharing import SharingLimits, TrainingPoll
from src.core.serving_latency import (
    ServingRequestTiming,
    select_native_overlap,
    summarize_latencies,
)
from src.core.serving_ports import ServingConfiguration
from src.shared.process_memory import ProcessRssSampler

PACKETS = 192
GUARD_INTERVAL = 8
DELAY = (2, 4, 6)
REFERENCE = ReferencePolicy("periodic", period=2)
VERSIONS = ("mixed-original", "mixed-updated")
WALL = 30
RSS = 256 * 1024**2
REPORT_BYTES = 2 * 1024**2
Row = dict[str, Any]


def describe() -> Row:
    return dict(
        protocol="mixed_feedback_serving_v1",
        arms=["clean", "corrupted"],
        learner="native_wake_publication seed 23 NumPy BP 2-4-1 rate 0.15",
        reference=asdict(REFERENCE),
        guard=asdict(POLICY),
        train="old x0 then new x1, negative/positive at 0.8, other axis zero",
        feedback="sign. Corrupted flips new at 17-80, else negative old every 16th",
        observed_ticks="10 times one-based packet index",
        delay_cycle=DELAY,
        lease_deferral_every=4,
        guard_interval=GUARD_INTERVAL,
        guard_magnitude=0.7,
        serving_magnitude=0.6,
        publish="accepted last guard only",
        limits_per_arm=dict(
            packets=PACKETS,
            updates=PACKETS,
            decisions=2 * PACKETS + PACKETS // 4,
            serving_calls=2 * PACKETS + 1,
            wall_seconds=WALL,
            sampled_rss_bytes=RSS,
        ),
        report_bytes=REPORT_BYTES,
    )


def _axes(magnitude: float):
    return np.array([[-magnitude, 0.0], [magnitude, 0.0], [0.0, -magnitude], [0.0, magnitude]])


def _feedback(index: int, corrupted: bool):
    targets = np.array([[0.0], [1.0], [0.0], [1.0]])
    if corrupted:
        if 17 <= index <= 80:
            targets[2:] = 1 - targets[2:]
        elif index % 16 == 0:
            targets[0] = 1.0
    return targets


def _guard(task: str, tick: int):
    return GuardBatch(
        task,
        ((task, "negative"), (task, "positive")),
        tick,
        _axes(0.7)[:2] if task == "old" else _axes(0.7)[2:],
        np.array([[0.0], [1.0]]),
        "inner_guard",
    )


def _summary(requests):
    result = asdict(summarize_latencies(requests))
    values = sorted(r.end_ns - r.start_ns for r in requests)
    result["p99_ns"] = values[ceil(len(values) * 0.99) - 1] if values else None
    return result


def _score(prediction):
    result = {}
    for name, p in (("old", prediction[:2]), ("new", prediction[2:])):
        targets = np.array([[0.0], [1.0]])
        result[name] = dict(
            accuracy=float(np.mean((p >= 0.5) == targets)),
            utility=float(1 - np.mean((p - targets) ** 2)),
        )
    return result


def _matches_receipt(actual: Any, expected: Any) -> bool:
    # Follow only the known record shape. Plain equality accepts True for one paid update.
    if type(actual) is not type(expected):
        return False
    if is_dataclass(expected):
        return all(
            _matches_receipt(getattr(actual, f.name), getattr(expected, f.name))
            for f in fields(expected)
        )
    if isinstance(expected, tuple):
        return len(actual) == len(expected) and all(
            _matches_receipt(a, b) for a, b in zip(actual, expected, strict=True)
        )
    return bool(actual == expected)


class _Stream:
    def __init__(self, arm: Row, budget: ToyBudgetSession):
        self.arm = arm
        self.budget = budget
        self.clock = LogicalClock()
        self.observer = NativeTimingObserver()
        self.source = _source()
        self.initial = _digest(self.source.snapshot_state())
        self.actor = PromotableActor(
            self.source,
            version=VERSIONS[0],
            configuration=ServingConfiguration(1, 1),
            feature_digest=_digest,
            metadata={"scope": "mixed_feedback"},
        )
        self.runtime = ActorShadowRuntime(
            ObservedLearner(self.source, self.observer),
            actor_version=VERSIONS[0],
            candidate_version=VERSIONS[1],
            clock=self.clock,
            budget=budget,
            max_experiences=PACKETS,
            max_consolidations=0,
            actor=self.actor,
        )
        self.gate = ServingPriorityGate(
            SharingLimits(1, PACKETS, 1), resource_available=lambda: True
        )
        self.decisions = 2 * PACKETS + PACKETS // 4
        self.shared = ResourceSharedRuntime(
            self.runtime,
            self.gate,
            action_envelope=AdaptationEnvelope(
                (AdaptationAction("wait"), AdaptationAction("wake1", 1)), self.decisions, PACKETS
            ),
        )
        self.controller = _controller(self.actor, self.source, policy_override=POLICY)
        self.requests: list[ServingRequestTiming] = []
        self.query = _axes(0.6)
        self.baseline: np.ndarray | None = None

    def _read(self, index: int, *, idle: bool):
        version, returned = VERSIONS[0], False
        start = perf_counter_ns()
        try:
            read = self.shared.predict(self.query)
            returned, version = True, read.actor_version
        finally:
            self.requests.append(
                ServingRequestTiming(
                    "idle" if idle else "shared",
                    None if idle else index,
                    index,
                    start,
                    perf_counter_ns(),
                    version,
                    returned,
                )
            )
        p = read.prediction
        if version != VERSIONS[0] or p.shape != (4, 1) or not np.all((0 <= p) & (p <= 1)):
            raise ValueError("invalid incumbent forecast")
        if self.baseline is None:
            self.baseline = p.copy()
            self.arm["initial_prediction"] = p.tolist()
        elif not np.array_equal(self.baseline, p):
            raise ValueError("unpublished update affected serving")

    def _choose(self, row, ready):
        observation = ReferenceObservation(
            self.clock.now(),
            self.decisions,
            ready,
            PACKETS - self.budget.updates_completed,
            self.actor.version,
        )
        choice = choose_reference(REFERENCE, observation)
        row["choices"].append(asdict(choice))
        self.decisions -= 1
        if choice.action_id != ("wake1" if ready else "wait"):
            raise ValueError("unexpected reference action")
        return choice.action_id

    def _check_poll(self, poll, index, row, *, denied=False):
        # Only this fixed stream requires a single wake or a complete deferral.
        action = row["choices"][-1]["action_id"]
        woke = action == "wake1" and not denied
        paid = index if woke else index - 1
        applied = self.runtime.applied_updates
        snapshot = self.shared.adaptation_snapshot()
        decisions = snapshot.envelope.max_decisions - self.decisions
        progress = AdaptationProgress(
            decisions_attempted=decisions,
            decisions_returned=decisions,
            wake_admissions=paid,
            native_attempts=paid,
            native_completions=paid,
            poll_updates_returned=paid,
        )
        if len(applied) != paid or self.budget.updates_completed != paid:
            raise ValueError("unexpected applied TRAIN count")
        training = TrainingPoll(applied[-1:] if woke else (), "serving_active" if denied else None)
        if woke:
            # Preserve the paid ledger even if the returned poll cannot be serialized.
            row["training"] = asdict(training)
        expected = AdaptationPoll(action, int(action == "wake1"), training, progress)
        if not _matches_receipt(snapshot.progress, progress) or not _matches_receipt(
            poll, expected
        ):
            raise ValueError("controller receipt diverged from mixed stream")
        return training

    def _arrive(self, index, row):
        self.clock.advance_to(index * 10)
        batch = Experience(
            f"packet-{index}",
            "mixed-train",
            self.clock.now(),
            VERSIONS[0],
            _axes(0.8),
            "train",
            ExperiencePermissions(training=True),
        )
        self.runtime.record_experience(batch)
        waiting = self.shared.train_action(self._choose(row, 0))
        self._check_poll(waiting, index, row)
        self._read(index, idle=True)
        self.clock.advance_to(self.clock.now() + DELAY[(index - 1) % len(DELAY)])
        labels = _feedback(index, self.arm["name"] == "corrupted")
        row.update(labels=labels[:, 0].tolist(), arrived=self.clock.now())
        self.runtime.record_label(
            LabelArrival(
                f"label-{index}",
                batch.sample_id,
                batch.episode_id,
                self.clock.now(),
                VERSIONS[0],
                labels,
            )
        )
        if index % 4 == 0:
            with self.gate.serving():
                denied = self.shared.train_action(self._choose(row, 1))
            row["deferred"] = self._check_poll(denied, index, row, denied=True).deferred_reason

    def _wake(self, index, row, worker):
        self.observer.begin_block(index)
        future = worker.submit(self.shared.train_action, self._choose(row, 1))
        # A signal opens the serving window. Only measured interval overlaps count.
        if self.observer.started.wait(timeout=2):
            self._read(index, idle=False)
        poll = self._check_poll(future.result(timeout=2), index, row)
        if len(self.requests) != 2 * index:
            raise ValueError("missing shared read")
        receipt = poll.updates[0]
        if (
            receipt.episode_id != "mixed-train"
            or receipt.actor_version != VERSIONS[0]
            or receipt.learner_version != VERSIONS[1]
            or receipt.sample_id != f"packet-{index}"
            or receipt.event_id != f"label-{index}"
            or receipt.observed_at != index * 10
            or receipt.arrived_at != row["arrived"]
            or receipt.applied_at != row["arrived"]
            or receipt.update_number != index
        ):
            raise ValueError("wake consumed an unexpected TRAIN packet")

    def _check_guard(self, index, row):
        tick = self.clock.now()
        row["guard_attempted"] = True
        try:
            ticket = self.controller.prepare(
                self.runtime,
                _guard("new", tick),
                _guard("old", tick),
                now=tick,
                training_ids=frozenset(("mixed-train", f"packet-{n}") for n in range(1, index + 1)),
            )
        except PromotionRejected as denial:
            row["guard"] = asdict(denial.report)
        else:
            row["guard"] = asdict(ticket.report)
            if index == PACKETS:
                self.arm["publication"] = asdict(self.controller.commit(self.runtime, ticket))
            else:
                self.controller.discard(ticket)
                row["discarded"] = True

    def execute(self):
        with ThreadPoolExecutor(max_workers=1) as worker:
            for index in range(1, PACKETS + 1):
                self.budget.before_final()
                row: Row = dict(index=index, choices=[])
                self.arm["stream"].append(row)
                self._arrive(index, row)
                self._wake(index, row, worker)
                if index % GUARD_INTERVAL == 0:
                    if _digest(self.actor.snapshot_state().state) != self.initial:
                        raise ValueError("incumbent changed before final guard")
                    memory = self.budget.process_rss_sampler
                    if memory is None:
                        raise ValueError("missing RSS sampler")
                    row["peak_bytes"] = memory.snapshot().peak_bytes
                    self._check_guard(index, row)
        self._finish()

    def _finish(self):
        published = int(self.arm["publication"] is not None)
        self.arm["terminal_attempted"] = True
        read = self.shared.serve(self.query, now=self.clock.now())
        self.arm["terminal_prediction"] = read.prediction.tolist()
        self.arm["terminal_version"] = read.actor_version
        if (
            (read.generation, read.actor_version) != (published, VERSIONS[published])
            or read.prediction.shape != (4, 1)
            or not np.all((0 <= read.prediction) & (read.prediction <= 1))
            or self.baseline is None
            or (not published and not np.array_equal(read.prediction, self.baseline))
        ):
            raise ValueError("terminal serving diverged from publication")
        expected = (
            self.runtime.candidate_snapshot().state if published else self.source.snapshot_state()
        )
        if _digest(self.actor.snapshot_state().state) != _digest(expected):
            raise ValueError("served model and authorized state differ")
        self._verify_counts()
        self.budget.before_final()
        self.budget.complete_memory()

    def _verify_counts(self):
        progress = self.shared.adaptation_snapshot().progress
        gate = self.gate.snapshot()
        self.arm["source_unchanged"] = _digest(self.source.snapshot_state()) == self.initial
        if (
            not self.arm["source_unchanged"]
            or self.decisions != 0
            or progress.decisions_returned != 2 * PACKETS + PACKETS // 4
            or progress.decisions_attempted != progress.decisions_returned
            or progress.unreturned_work_unknown
            or set(
                (
                    progress.native_attempts,
                    progress.native_completions,
                    progress.poll_updates_returned,
                    progress.wake_admissions,
                    gate.admitted_updates,
                    self.budget.updates_completed,
                    len(self.observer.calls),
                )
            )
            != {PACKETS}
            or any(
                not call.completed or call.block != n
                for n, call in enumerate(self.observer.calls, 1)
            )
            or gate.active_serving_requests
            or gate.training_active
            or dict(gate.deferrals) != {"serving_active": PACKETS // 4}
        ):
            raise ValueError("incomplete or inconsistent serving ledger")

    def retain(self):
        self.arm.update(
            progress=asdict(self.shared.adaptation_snapshot().progress),
            sharing=asdict(self.gate.snapshot()),
            updates=self.budget.updates_completed,
            native=[asdict(c) for c in self.observer.calls],
            requests=[asdict(r) for r in self.requests],
        )

    def scores(self):
        idle = tuple(r for r in self.requests if r.phase == "idle")
        shared = tuple(r for r in self.requests if r.phase == "shared")
        overlapping = select_native_overlap(shared, self.observer.calls)
        return dict(
            idle=_summary(idle),
            shared=_summary(shared),
            overlapping=_summary(overlapping),
            before=_score(self.baseline),
            after=_score(np.array(self.arm["terminal_prediction"])),
        )


def run() -> Row:
    result: Row = dict(protocol=describe(), status="incomplete", arms=[])
    scores = {}
    start = perf_counter()
    try:
        with ProcessRssSampler(interval_seconds=0.01) as memory:
            for name in ("clean", "corrupted"):
                arm: Row = dict(name=name, status="incomplete", stream=[], publication=None)
                result["arms"].append(arm)
                budget = ToyBudgetSession(
                    ToyExecutionBudget(
                        max_training_updates=PACKETS,
                        max_wall_seconds=WALL,
                        max_process_rss_bytes=RSS,
                    ),
                    perf_counter,
                )
                budget.attach_memory(memory)
                stream = _Stream(arm, budget)
                try:
                    stream.execute()
                    scores[name] = stream.scores()
                finally:
                    stream.retain()
                    arm["seconds"] = perf_counter() - budget.started_at
                    arm["memory"] = asdict(memory.snapshot())
                budget.before_final()
                arm["status"] = "complete"
        result.update(status="complete", scores=scores)
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    result["seconds"] = perf_counter() - start
    return result


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.describe:
        print(json.dumps(describe(), indent=2))
        return 0
    try:
        with args.output.open("xb") as output:
            report = run()
            raw = (json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n").encode()
            if len(raw) > REPORT_BYTES:
                raise ValueError("mixed feedback ledger too large")
            output.write(raw)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
