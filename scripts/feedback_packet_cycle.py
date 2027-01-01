"""Serial TRAIN over three packets or the full schedule with synchronous guards."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Lock
from typing import Never

from scripts.feedback_guard_meter import GuardMeter, GuardWork
from scripts.feedback_packet_writer import (
    _CANDIDATE,
    _SOURCE,
    _Boundary,
    _TrainOnly,
    _scheduled_arrival,
    _scheduled_observation,
    PacketTiming,
)
from scripts.feedback_release_floor import PacketRelease
from scripts.feedback_train_blocks import (
    ArrivedRows,
    Matrix,
    ObservedRows,
    RestorationMeter,
    RestorationWork,
    Train,
)
from scripts.long_feedback_schedule import Packet, SCHEDULE
from src.app.experience_inbox import ExperienceInbox
from src.app.resource_sharing import ServingPriorityGate
from src.app.toy_execution_budget import ToyBudgetSession
from src.core.experience import (
    AppliedExperience,
    Experience,
    LabelArrival,
    LogicalClock,
    require_tick,
)
from src.core.resource_sharing import DeferReason, SharingLimits, TrainingPoll


@dataclass(frozen=True, slots=True)
class CycleWork:
    """Cumulative charges and a fixed timing slot for each identity, even on failure."""

    terminal: bool
    decisions: int
    deferrals: int
    admitted: int
    restoration: RestorationWork
    sink_attempted: int
    sink_returned: int
    completed: int
    applied: tuple[AppliedExperience, ...]
    timings: tuple[PacketTiming, ...]


class _Cycle:
    """Bind fresh owners exclusively for TRAIN. Serving can share the original gate."""

    _packets: tuple[Packet, ...]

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
            raise ValueError("expected one clock interval and callable cycle ports")
        count = len(self._packets)
        quota = "three-update" if count == 3 else "512-update"
        if (
            type(budget) is not ToyBudgetSession
            or budget.budget.max_training_updates != count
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
            raise ValueError(f"expected an unused {quota} budget and original sharing gate")
        snapshot = gate.snapshot()
        if (
            snapshot.limits != SharingLimits(1, count, 1)
            or snapshot.admitted_updates
            or snapshot.training_active
            or snapshot.deferrals
        ):
            raise ValueError(f"expected a fresh {quota} serving gate")
        self._origin = origin_ns
        self._clock = _Boundary(origin_ns, deadline_ns, now_ns, wait_until, cancelled)
        self._gate, self._budget = gate, budget
        self._tick = LogicalClock()
        self._meter = RestorationMeter(count)
        self._port = _TrainOnly(self._meter, train, self._clock.check)
        self._inbox: ExperienceInbox[ObservedRows, ArrivedRows, Never, object] = ExperienceInbox(
            self._port,
            clock=self._tick,
            budget=budget,
            learner_version=_CANDIDATE,
            max_experiences=count,
            training_role="train",
        )
        self._releases = tuple(
            PacketRelease(
                packet.number,
                origin_ns=origin_ns,
                deadline_ns=deadline_ns,
                wait_until=self._clock.wait,
            )
            for packet in self._packets
        )
        self._timings = [PacketTiming() for _ in self._packets]
        self._decisions = self._deferrals = 0
        self._entry = Lock()
        self._spent = False
        self._reentered = False
        self._result: tuple[AppliedExperience, ...] | None = None

    @property
    def work(self) -> CycleWork:
        """Terminal marks a consumed cycle, including a call still in progress."""
        return CycleWork(
            self._spent,
            self._decisions,
            self._deferrals,
            self._gate.snapshot().admitted_updates,
            self._meter.work,
            self._port.attempted,
            self._port.returned,
            self._budget.updates_completed,
            self._inbox.applied_updates,
            tuple(self._timings),
        )

    def _check_owner(self) -> None:
        """Only the guarded schedule adds checks between committed updates."""

    def _poll(self, packet: Packet, tick: int) -> TrainingPoll:
        self._tick.advance_to(tick)
        self._clock.check()
        self._check_owner()
        self._decisions += 1
        index = packet.number - 1
        prior = self._inbox.applied_updates
        reason: DeferReason | None = None

        @contextmanager
        def admission() -> Iterator[bool]:
            nonlocal reason
            with self._gate.training() as decision:
                reason = decision.reason
                if reason is not None:
                    self._deferrals += 1
                    timing = self._timings[index]
                    self._timings[index] = (
                        replace(timing, first_deferred_reason=reason)
                        if tick == packet.label_tick
                        else replace(timing, second_deferred_reason=reason)
                    )
                self._clock.check()
                yield decision.allowed

        updates = self._inbox.drain(max_updates=1, before_each_update=admission)
        paid = int(reason is None)
        total = index + paid
        work = self.work
        if (
            len(prior) != index
            or len(updates) != paid
            or work.applied != prior + updates
            or work.completed != total
            or work.admitted != total
            or work.restoration.charged != total
            or work.restoration.attempted != total
            or work.restoration.returned != total
            or work.sink_attempted != total
            or work.sink_returned != total
        ):
            raise ValueError("inconsistent cumulative admission, restoration or committed receipt")
        return TrainingPoll(updates, reason)

    def run(
        self,
        observe: Callable[[int], Experience[Matrix]],
        arrive: Callable[[int], LabelArrival[Matrix]],
    ) -> tuple[AppliedExperience, ...]:
        """Request observations and labels by packet number. Never renew a failed cycle."""
        with self._entry:
            if self._spent:
                self._reentered = True
                raise RuntimeError("packet cycle already consumed")
            self._spent = True

        self._check_owner()
        for index, packet in enumerate(self._packets):
            number = packet.number
            release = self._releases[index]
            wake = self._clock.wait(self._origin + SCHEDULE.writer_ns(packet.observation_tick))
            self._timings[index] = PacketTiming(observation_wake_ns=wake)
            self._check_owner()
            self._tick.advance_to(packet.observation_tick)
            self._decisions += 1
            source = _scheduled_observation(observe(number), packet)
            self._clock.check()
            self._inbox.record_experience(source)
            observed = self._clock.check()
            self._timings[index] = replace(self._timings[index], observation_return_ns=observed)
            label_wake = release.label(observed)
            self._timings[index] = replace(self._timings[index], label_wake_ns=label_wake)

            tick = packet.label_tick
            self._tick.advance_to(tick)
            label = _scheduled_arrival(arrive(number), packet)
            self._clock.check()
            self._inbox.record_label(label)
            poll = self._poll(packet, tick)
            returned = self._clock.check()
            self._timings[index] = replace(self._timings[index], first_poll_return_ns=returned)
            later = release.after_first_poll(returned, poll.deferred_reason)
            if later is not None:
                self._timings[index] = replace(self._timings[index], deferred_wake_ns=later)
                tick = packet.deferred_tick
                poll = self._poll(packet, tick)
                self._timings[index] = replace(
                    self._timings[index], second_poll_return_ns=self._clock.check()
                )
                if poll.deferred_reason is not None:
                    raise ValueError("second deferral is terminal")

            (receipt,) = poll.updates
            if receipt != AppliedExperience(
                f"packet-{number}",
                "pilot",
                f"label-{number}",
                _SOURCE,
                _CANDIDATE,
                packet.observation_tick,
                packet.label_tick,
                tick,
                number,
                receipt.diagnostic,
            ):
                raise ValueError("update source, learner, event or clock mismatch")
            if packet.guard_due:
                self._guard(number)
        receipts = self._inbox.applied_updates
        with self._entry:
            self._result = receipts
        return receipts

    def _guard(self, number: int) -> None:
        raise RuntimeError("guard due without a guarded cycle")


class PacketCycle(_Cycle):
    """Use the original three identities, before the first guard is due."""

    _packets = SCHEDULE.packets[:3]


class GuardedCycle(_Cycle):
    """Check every eighth committed packet. A recommendation never publishes a model."""

    _packets = SCHEDULE.packets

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
        guard: Callable[[int], bool],
    ) -> None:
        require_tick(origin_ns, "origin")
        require_tick(deadline_ns, "deadline")
        if deadline_ns > origin_ns + SCHEDULE.publish_by_ns:
            raise ValueError("guarded deadline exceeds the scheduled publication boundary")
        if not callable(guard):
            raise ValueError("expected a callable guard")
        super().__init__(
            origin_ns=origin_ns,
            deadline_ns=deadline_ns,
            now_ns=now_ns,
            wait_until=wait_until,
            cancelled=cancelled,
            gate=gate,
            budget=budget,
            train=train,
        )
        self._guards = GuardMeter(guard, self._checked_guard_time)

    def _check_owner(self) -> None:
        # At quiescent boundaries every returned sink call has a reconciled commit.
        # Serving is allowed to remain active while the TRAIN owner stays exclusive.
        expected = self._port.returned
        snapshot = self._gate.snapshot()
        if (
            snapshot.training_active
            or snapshot.admitted_updates != expected
            or sum(count for _, count in snapshot.deferrals) != self._deferrals
            or self._budget.updates_completed != expected
            or self._budget.replay_examples_completed != 0
        ):
            raise ValueError("guarded TRAIN owner accounting changed")

    def _checked_guard_time(self) -> int:
        stamp = self._clock.check()
        self._check_owner()
        return stamp

    def _guard(self, number: int) -> None:
        self._checked_guard_time()
        self._guards.evaluate(number)

    def returned(self, receipts: object) -> bool:
        """Require the original successful return and exactly one entry attempt."""
        with self._entry:
            return not self._reentered and self._result is not None and receipts is self._result

    def assessing(self, number: int) -> bool:
        """True only in the live guard callback for this committed prefix."""
        return self._guards.assessing(number)

    @property
    def guards(self) -> GuardWork:
        return self._guards.work
