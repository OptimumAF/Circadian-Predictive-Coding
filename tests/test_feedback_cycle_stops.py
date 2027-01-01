"""Stop one scripted writer at a known boundary and inspect only the paid prefix."""

import numpy as np
import pytest

from scripts.feedback_packet_cycle import PacketCycle
from scripts.feedback_packet_writer import PacketTiming
from scripts.feedback_train_blocks import RestorationWork
from src.app.resource_sharing import ServingPriorityGate
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.experience import AppliedExperience, Experience, ExperiencePermissions, LabelArrival
from src.core.learner_ports import TrainingDiagnostic
from src.core.resource_sharing import SharingLimits
from test_feedback_cycle_timing import tiny_cycle


MS = 1_000_000
ORIGIN = 1000 * MS
LIMIT = 2550 * MS
WAKES = tuple(ms * MS for ms in (1080, 1130, 1680, 1780, 2280, 2430))
TICKS = ((0, 2), (24, 28), (48, 54))
DIAGNOSTIC = TrainingDiagnostic("inert", 0.25)


class PortFault(Exception):
    """Distinct exception to check that the caller receives the actual callback failure."""


class Script:
    def __init__(self, case, wait_count):
        self.case = case
        self.fault = PortFault(case)
        self.ns = ORIGIN
        self.targets = WAKES[:wait_count]
        self.waits: list[int] = []
        self.observed: list[int] = []
        self.labels: list[int] = []
        self.entered: list[int] = []
        self.reads = 0
        self.cancelled = case == "pre-cancel"
        self.sealed = False
        self.gate = ServingPriorityGate(SharingLimits(1, 3, 1), resource_available=lambda: True)
        self.budget = ToyBudgetSession(
            ToyExecutionBudget(max_training_updates=3), lambda: self.ns / 1_000_000_000
        )
        self.cycle = PacketCycle(
            origin_ns=ORIGIN,
            deadline_ns=LIMIT,
            now_ns=self.now,
            wait_until=self.wait,
            cancelled=self.is_cancelled,
            gate=self.gate,
            budget=self.budget,
            train=self.sink,
        )

    def is_cancelled(self):
        assert not self.sealed, "reentered a spent cycle"
        return self.cancelled

    def now(self):
        self.reads += 1
        assert self.reads <= 64
        return self.ns

    def wait(self, target):
        assert len(self.waits) < len(self.targets)
        assert self.ns <= target == self.targets[len(self.waits)]
        self.waits.append(target)
        self.ns = target
        if self.case == "backwards" and len(self.waits) == 3:
            # Wake one nanosecond later than the next independent clock reading.
            return target + 1
        if self.case == "cancel-label" and len(self.waits) == 4:
            self.cancelled = True
        if self.case == "deadline" and len(self.waits) == 6:
            self.ns = LIMIT
        return self.ns

    def observe(self, number):
        assert number == len(self.observed) + 1 <= 3
        self.observed.append(number)
        if self.case == "observe" and number == 2:
            raise self.fault
        return Experience(
            f"packet-{number}",
            "pilot",
            TICKS[number - 1][0],
            "pilot-base",
            np.full((4, 2), number, dtype=np.float64),
            "train",
            ExperiencePermissions(training=True),
        )

    def arrive(self, number):
        assert number == len(self.labels) + 1 == self.observed[-1] <= 3
        self.labels.append(number)
        if self.case == "arrive" and number == 3:
            raise self.fault
        return LabelArrival(
            f"label-{number}",
            f"packet-{number}",
            "pilot",
            TICKS[number - 1][1],
            "pilot-base",
            np.array([[0.0], [1.0], [0.0], [1.0]]),
        )

    def sink(self, features, targets):
        number = len(self.entered) + 1
        assert number <= 3 and number == self.labels[-1]
        self.entered.append(number)
        assert self.gate.snapshot().training_active
        assert self.budget.updates_completed == number - 1
        assert features.shape == (8, 2) and targets.shape == (8, 1)
        assert (features == number).all()
        if number == 2:
            if self.case == "uncertain":
                raise self.fault
            if self.case == "invalid":
                return None
            if self.case == "post-deadline":
                self.ns = LIMIT
        if number == 3 and self.case == "post-cancel":
            self.cancelled = True
        return DIAGNOSTIC


def _receipts(count):
    return tuple(
        AppliedExperience(
            f"packet-{n}",
            "pilot",
            f"label-{n}",
            "pilot-base",
            "pilot-new",
            observed,
            labelled,
            labelled,
            n,
            DIAGNOSTIC,
        )
        for n, (observed, labelled) in enumerate(TICKS[:count], start=1)
    )


def _timings(case, decisions):
    # A committed update and a checked physical poll return are different facts.
    # A rejected wake on the next packet preserves the preceding poll stamp
    # even though the writer never reaches another decision.
    checked_returns = {
        "pre-cancel": 0,
        "observe": 1,
        "arrive": 2,
        "backwards": 1,
        "cancel-label": 1,
        "deadline": 2,
        "uncertain": 1,
        "invalid": 1,
        "post-deadline": 1,
        "post-cancel": 2,
    }[case]
    result = []
    for i in range(3):
        wake, label = WAKES[2 * i : 2 * i + 2]
        if decisions <= 2 * i:
            result.append(PacketTiming())
        elif decisions == 2 * i + 1:
            result.append(
                PacketTiming(
                    observation_wake_ns=wake,
                    observation_return_ns=None if case == "observe" else wake,
                    label_wake_ns=label if case == "arrive" else None,
                )
            )
        else:
            result.append(
                PacketTiming(
                    observation_wake_ns=wake,
                    observation_return_ns=wake,
                    label_wake_ns=label,
                    first_poll_return_ns=label if i < checked_returns else None,
                )
            )
    return tuple(result)


@pytest.mark.parametrize(
    "case,error,waits,decisions,attempts,returned,completed",
    [
        ("pre-cancel", RuntimeError, 0, 0, 0, 0, 0),
        ("observe", PortFault, 3, 3, 1, 1, 1),
        ("arrive", PortFault, 6, 5, 2, 2, 2),
        ("backwards", ValueError, 3, 2, 1, 1, 1),
        ("cancel-label", RuntimeError, 4, 3, 1, 1, 1),
        ("deadline", TimeoutError, 6, 5, 2, 2, 2),
        ("uncertain", PortFault, 4, 4, 2, 1, 1),
        ("invalid", ValueError, 4, 4, 2, 2, 1),
        ("post-deadline", TimeoutError, 4, 4, 2, 2, 2),
        ("post-cancel", RuntimeError, 6, 6, 3, 3, 3),
    ],
)
def test_paid_prefix_is_final_at_each_stop(
    monkeypatch, case, error, waits, decisions, attempts, returned, completed
):
    script = Script(case, waits)
    cycle = script.cycle
    tiny_cycle(monkeypatch, cycle)
    initial = cycle.work
    with pytest.raises(error) as end:
        cycle.run(script.observe, script.arrive)
    if error is PortFault:
        assert end.value is script.fault

    work = cycle.work
    gate = script.gate.snapshot()
    assert not initial.terminal and initial.timings == (PacketTiming(),) * 3
    assert initial.applied == () and initial.restoration == RestorationWork()
    assert work.terminal and work.decisions == decisions
    assert work.timings == _timings(case, decisions)
    assert not gate.training_active and gate.deferrals == () and work.deferrals == 0
    assert gate.admitted_updates == work.admitted == work.sink_attempted == attempts
    assert work.sink_returned == returned
    assert work.restoration == RestorationWork(
        attempts, attempts * 8, attempts * 192, attempts, returned
    )
    assert work.completed == script.budget.updates_completed == completed
    assert work.applied == _receipts(completed)
    assert script.budget.replay_examples_completed == 0

    script.sealed = True
    samples = script.reads
    with pytest.raises(RuntimeError, match="consumed"):
        cycle.run(script.observe, script.arrive)
    assert cycle.work == work and script.gate.snapshot() == gate and script.reads == samples
    assert script.budget.updates_completed == completed
    assert tuple(script.waits) == script.targets
    assert script.observed == list(range(1, (decisions + 1) // 2 + 1))
    assert script.labels == list(range(1, decisions // 2 + int(case == "arrive") + 1))
    assert script.entered == list(range(1, attempts + 1))
