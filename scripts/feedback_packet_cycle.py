"""One serial TRAIN cycle over the first three delayed feedback packets."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Lock
from typing import Never

from scripts.feedback_packet_writer import (
    _CANDIDATE,
    _SOURCE,
    _Boundary,
    _TrainOnly,
    _arrival,
    _observation,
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

_PACKETS = SCHEDULE.packets[:3]
_LIMITS = SharingLimits(1, 3, 1)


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


class PacketCycle:
    """Bind fresh owners exclusively for TRAIN. Serving can share the original gate."""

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
        if (
            type(budget) is not ToyBudgetSession
            or budget.budget.max_training_updates != 3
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
            raise ValueError("expected an unused three-update budget and original sharing gate")
        snapshot = gate.snapshot()
        if (
            snapshot.limits != _LIMITS
            or snapshot.admitted_updates
            or snapshot.training_active
            or snapshot.deferrals
        ):
            raise ValueError("expected a fresh three-update serving gate")
        self._origin = origin_ns
        self._clock = _Boundary(origin_ns, deadline_ns, now_ns, wait_until, cancelled)
        self._gate, self._budget = gate, budget
        self._tick = LogicalClock()
        self._meter = RestorationMeter(3)
        self._port = _TrainOnly(self._meter, train, self._clock.check)
        self._inbox: ExperienceInbox[ObservedRows, ArrivedRows, Never, object] = ExperienceInbox(
            self._port,
            clock=self._tick,
            budget=budget,
            learner_version=_CANDIDATE,
            max_experiences=3,
            training_role="train",
        )
        self._releases = tuple(
            PacketRelease(
                packet.number,
                origin_ns=origin_ns,
                deadline_ns=deadline_ns,
                wait_until=self._clock.wait,
            )
            for packet in _PACKETS
        )
        self._timings = [PacketTiming() for _ in _PACKETS]
        self._decisions = self._deferrals = 0
        self._entry = Lock()
        self._spent = False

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

    def _poll(self, packet: Packet, tick: int) -> TrainingPoll:
        self._tick.advance_to(tick)
        self._clock.check()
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
                raise RuntimeError("packet cycle already consumed")
            self._spent = True

        for index, packet in enumerate(_PACKETS):
            number = packet.number
            release = self._releases[index]
            wake = self._clock.wait(self._origin + SCHEDULE.writer_ns(packet.observation_tick))
            self._timings[index] = PacketTiming(observation_wake_ns=wake)
            self._tick.advance_to(packet.observation_tick)
            self._decisions += 1
            source = _observation(observe(number), number)
            self._clock.check()
            self._inbox.record_experience(source)
            observed = self._clock.check()
            self._timings[index] = replace(self._timings[index], observation_return_ns=observed)
            label_wake = release.label(observed)
            self._timings[index] = replace(self._timings[index], label_wake_ns=label_wake)

            tick = packet.label_tick
            self._tick.advance_to(tick)
            label = _arrival(arrive(number), number)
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
        return self._inbox.applied_updates
