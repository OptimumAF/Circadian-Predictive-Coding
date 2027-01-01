"""One optional packet connecting physical release, causal inbox admission and paid TRAIN."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Lock
from typing import Never

from scripts.feedback_release_floor import PacketRelease
from scripts.feedback_train_blocks import (
    ArrivedRows,
    Matrix,
    ObservedRows,
    RestorationMeter,
    RestorationWork,
    Train,
)
from scripts.long_feedback_schedule import SCHEDULE, Packet
from src.app.experience_inbox import ExperienceInbox
from src.app.resource_sharing import ServingPriorityGate
from src.app.toy_execution_budget import ToyBudgetSession
from src.core.experience import (
    AppliedExperience,
    Experience,
    ExperiencePermissions,
    LabelArrival,
    LogicalClock,
    require_tick,
    validate_experience,
    validate_experience_permissions,
    validate_label_arrival,
)
from src.core.learner_ports import TrainingDiagnostic
from src.core.resource_sharing import DeferReason, SharingLimits, TrainingPoll

_SOURCE = "pilot-base"
_CANDIDATE = "pilot-new"


def _identity(number: int) -> tuple[Packet, tuple[str, str], str]:
    """Bind the pilot source names to the first three global schedule entries."""
    if type(number) is not int or not 1 <= number <= 3:
        raise ValueError("expected packet number 1, 2 or 3")
    return _scheduled_identity(SCHEDULE.packets[number - 1])


def _scheduled_identity(packet: Packet) -> tuple[Packet, tuple[str, str], str]:
    """Require a canonical packet supplied by the owning cycle, never a caller's index."""
    if (
        type(packet) is not Packet
        or type(packet.number) is not int
        or not 1 <= packet.number <= len(SCHEDULE.packets)
        or SCHEDULE.packets[packet.number - 1] is not packet
    ):
        raise ValueError("expected an original scheduled packet")
    return packet, ("pilot", f"packet-{packet.number}"), f"label-{packet.number}"


_PACKET, _KEY, _EVENT = _identity(1)


@dataclass(frozen=True, slots=True)
class PacketTiming:
    """Checked physical boundaries in the writer's clock domain, including partial work.

    Wakes use the post-wait clock check. Observation return follows inbox storage.
    Denials are known at the gate, even if the poll's return check later fails.
    """

    observation_wake_ns: int | None = None
    observation_return_ns: int | None = None
    label_wake_ns: int | None = None
    first_poll_return_ns: int | None = None
    first_deferred_reason: DeferReason | None = None
    deferred_wake_ns: int | None = None
    second_poll_return_ns: int | None = None
    second_deferred_reason: DeferReason | None = None


@dataclass(frozen=True, slots=True)
class PacketWork:
    terminal: bool
    decisions: int
    deferrals: int
    admitted: int
    restoration: RestorationWork
    sink_attempted: int
    sink_returned: int
    completed: int
    applied: tuple[AppliedExperience, ...]
    timing: PacketTiming = PacketTiming()


class _Boundary:
    """Compare all absolute receipts on one injected cancellation-aware timebase."""

    def __init__(
        self,
        origin_ns: int,
        deadline_ns: int,
        now_ns: Callable[[], int],
        wait_until: Callable[[int], int],
        cancelled: Callable[[], bool],
    ) -> None:
        self._last_ns, self._deadline = origin_ns, deadline_ns
        self._now, self._wait_until, self._cancelled = now_ns, wait_until, cancelled

    def check(self) -> int:
        if self._cancelled() is not False:
            raise RuntimeError("packet cancelled")
        stamp = self._now()
        require_tick(stamp, "monotonic phase stamp")
        if stamp < self._last_ns:
            raise ValueError("physical clock moved backwards")
        if stamp >= self._deadline:
            raise TimeoutError("packet deadline reached")
        self._last_ns = stamp
        return stamp

    def wait(self, target: int) -> int:
        self.check()
        if target >= self._deadline:
            raise TimeoutError("scheduled release reached the deadline")
        actual = self._wait_until(target)
        require_tick(actual, "absolute wake")
        if actual < max(self._last_ns, target):
            raise ValueError("premature wake or clock regression")
        self._last_ns = actual
        return self.check()


class _TrainOnly:
    """The inbox can dispatch one update. No prediction or state export via this port."""

    def __init__(self, meter: RestorationMeter, train: Train, check: Callable[[], int]) -> None:
        self._meter = meter
        self._train = train
        self.attempted = self.returned = 0
        self._check = check

    def train_batch(self, features: ObservedRows, targets: ArrivedRows) -> TrainingDiagnostic:
        self._check()

        def enter(x: Matrix, y: Matrix) -> TrainingDiagnostic:
            self._check()
            self.attempted += 1
            result = self._train(x, y)
            self.returned += 1
            return result

        return self._meter.train_batch(features, targets, enter)

    def predict(self, features: ObservedRows) -> Never:
        raise RuntimeError("TRAIN-only owner")

    def snapshot_state(self) -> Never:
        raise RuntimeError("no snapshot authority")

    def restore_state(self, snapshot: object) -> Never:
        raise RuntimeError("no restore authority")


def _observation(source: Experience[Matrix], number: int = 1) -> Experience[ObservedRows]:
    return _scheduled_observation(source, _identity(number)[0])


def _scheduled_observation(source: Experience[Matrix], packet: Packet) -> Experience[ObservedRows]:
    _, key, _ = _scheduled_identity(packet)
    if type(source) is not Experience:
        raise ValueError("expected a TRAIN observation")
    validate_experience(source)
    validate_experience_permissions(source.permissions)
    if (
        source.key != key
        or source.model_version != _SOURCE
        or source.observed_at != packet.observation_tick
        or source.role != "train"
        or source.permissions != ExperiencePermissions(training=True)
        or source.candidate_ids
        or source.action_id is not None
        or source.reward is not None
    ):
        raise ValueError("expected the fixed observation with TRAIN-only permission")
    return Experience(
        source.sample_id,
        source.episode_id,
        source.observed_at,
        source.model_version,
        ObservedRows(source.features),
        source.role,
        source.permissions,
    )


def _arrival(label: LabelArrival[Matrix], number: int = 1) -> LabelArrival[ArrivedRows]:
    return _scheduled_arrival(label, _identity(number)[0])


def _scheduled_arrival(label: LabelArrival[Matrix], packet: Packet) -> LabelArrival[ArrivedRows]:
    _, key, event = _scheduled_identity(packet)
    if type(label) is not LabelArrival:
        raise ValueError("expected a TRAIN arrival")
    validate_label_arrival(label)
    if (
        label.key != key
        or label.event_id != event
        or label.model_version != _SOURCE
        or label.arrived_at != packet.label_tick
        or label.role != "train"
    ):
        raise ValueError("arrival identity, source, TRAIN role or logical tick differs")
    return LabelArrival(
        label.event_id,
        label.sample_id,
        label.episode_id,
        label.arrived_at,
        label.model_version,
        ArrivedRows(label.targets),
        label.role,
    )


class PacketWriter:
    """A trusted caller binds one fresh gate, session and absolute clock to packet one."""

    def __init__(
        self,
        *,
        origin_ns: int,
        deadline_ns: int,
        now_ns: Callable[[], int],
        wait_until: Callable[[int], int],
        cancelled: Callable[[], bool],
        gate: ServingPriorityGate,
        budget: ToyBudgetSession,
        train: Train,
    ) -> None:
        require_tick(origin_ns, "origin")
        require_tick(deadline_ns, "deadline")
        if deadline_ns <= origin_ns or not all(
            callable(port) for port in (now_ns, wait_until, cancelled, train)
        ):
            raise ValueError("expected one clock interval and callable writer ports")
        if (
            type(budget) is not ToyBudgetSession
            or budget.budget.max_training_updates != 1
            or budget.budget.max_hidden_width is not None
            or budget.budget.max_replay_examples is not None
            or (
                budget.budget.max_process_rss_bytes is not None
                and budget.process_rss_sampler is None
            )
            or budget.updates_completed
            or budget.replay_examples_completed
            or type(gate) is not ServingPriorityGate
        ):
            raise ValueError("expected an unused one-update budget and original sharing gate")
        snapshot = gate.snapshot()
        if (
            snapshot.limits != SharingLimits(1, 1, 1)
            or snapshot.admitted_updates
            or snapshot.training_active
            or snapshot.deferrals
        ):
            raise ValueError("expected a fresh one-attempt serving gate")
        self._origin = origin_ns
        boundary = _Boundary(origin_ns, deadline_ns, now_ns, wait_until, cancelled)
        self._check, self._wait = boundary.check, boundary.wait
        self._gate, self._budget = gate, budget
        self._tick = LogicalClock()
        self._meter = RestorationMeter(1)
        self._port = _TrainOnly(self._meter, train, self._check)
        self._inbox: ExperienceInbox[ObservedRows, ArrivedRows, Never, object] = ExperienceInbox(
            self._port,
            clock=self._tick,
            budget=budget,
            learner_version=_CANDIDATE,
            max_experiences=1,
            training_role="train",
        )
        self._release = PacketRelease(
            _PACKET.number,
            origin_ns=origin_ns,
            deadline_ns=deadline_ns,
            wait_until=self._wait,
        )
        self._decisions = self._deferrals = 0
        self._entry = Lock()
        self._timing = PacketTiming()
        self._spent = False

    @property
    def work(self) -> PacketWork:
        """Inspect paid, attempted and committed work after either success or failure."""
        return PacketWork(
            self._spent,
            self._decisions,
            self._deferrals,
            self._gate.snapshot().admitted_updates,
            self._meter.work,
            self._port.attempted,
            self._port.returned,
            self._budget.updates_completed,
            self._inbox.applied_updates,
            self._timing,
        )

    def _poll(self, tick: int) -> TrainingPoll:
        self._tick.advance_to(tick)
        self._check()
        self._decisions += 1
        reason: DeferReason | None = None

        @contextmanager
        def admission() -> Iterator[bool]:
            nonlocal reason
            with self._gate.training() as decision:
                reason = decision.reason
                if reason is not None:
                    self._deferrals += 1
                    if tick == _PACKET.label_tick:
                        self._timing = replace(self._timing, first_deferred_reason=reason)
                    else:
                        self._timing = replace(self._timing, second_deferred_reason=reason)
                self._check()
                yield decision.allowed

        updates = self._inbox.drain(max_updates=1, before_each_update=admission)
        paid = int(reason is None)
        work = self.work
        if (
            len(updates) != paid
            or work.completed != paid
            or work.admitted != paid
            or work.applied != updates
            or work.restoration.charged != paid
            or work.restoration.attempted != paid
            or work.restoration.returned != paid
            or work.sink_attempted != paid
            or work.sink_returned != paid
        ):
            raise ValueError("inconsistent admission, restoration or committed receipt")
        return TrainingPoll(updates, reason)

    def run(
        self,
        observe: Callable[[], Experience[Matrix]],
        arrive: Callable[[], LabelArrival[Matrix]],
    ) -> AppliedExperience:
        # Why: consume the only entry before any callback. Even a late stop or
        # indeterminate sink can never reopen this identity for another poll.
        with self._entry:
            if self._spent:
                raise RuntimeError("packet writer already consumed")
            self._spent = True
        wake = self._wait(self._origin + SCHEDULE.writer_ns(_PACKET.observation_tick))
        self._timing = replace(self._timing, observation_wake_ns=wake)
        self._tick.advance_to(_PACKET.observation_tick)
        self._decisions += 1
        source = _observation(observe())
        self._check()
        self._inbox.record_experience(source)
        observed = self._check()
        self._timing = replace(self._timing, observation_return_ns=observed)
        label_wake = self._release.label(observed)
        self._timing = replace(self._timing, label_wake_ns=label_wake)

        self._tick.advance_to(_PACKET.label_tick)
        label = _arrival(arrive())
        self._check()
        self._inbox.record_label(label)
        tick = _PACKET.label_tick
        poll = self._poll(tick)
        returned = self._check()
        self._timing = replace(self._timing, first_poll_return_ns=returned)
        later = self._release.after_first_poll(returned, poll.deferred_reason)
        if later is not None:
            self._timing = replace(self._timing, deferred_wake_ns=later)
            tick = _PACKET.deferred_tick
            poll = self._poll(tick)
            self._timing = replace(self._timing, second_poll_return_ns=self._check())
            if poll.deferred_reason is not None:
                raise ValueError("second deferral is terminal")

        (receipt,) = poll.updates
        if receipt != AppliedExperience(
            _KEY[1],
            _KEY[0],
            _EVENT,
            _SOURCE,
            _CANDIDATE,
            _PACKET.observation_tick,
            _PACKET.label_tick,
            tick,
            1,
            receipt.diagnostic,
        ):
            raise ValueError("update source, learner, event or clock mismatch")
        return receipt
