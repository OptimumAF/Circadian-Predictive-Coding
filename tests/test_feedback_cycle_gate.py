"""A scripted serving request at each label poll, with at most one later admission."""

from contextlib import ExitStack

import numpy as np
import pytest
from test_feedback_cycle_timing import tiny_cycle
from test_feedback_packet_writer import MS, ORIGIN, RESULT

from scripts.feedback_packet_cycle import PacketCycle
from scripts.feedback_packet_writer import PacketTiming
from scripts.feedback_train_blocks import RestorationWork
from src.app.resource_sharing import ServingPriorityGate
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.experience import Experience, ExperiencePermissions, LabelArrival
from src.core.resource_sharing import SharingLimits


class Lane:
    def __init__(self, serving, stop, reason, direct):
        self.serving = serving
        self.stop, self.reason, self.direct = stop, reason, direct
        self.now = ORIGIN
        self.waits: list[int] = []
        self.probes: list[int] = []
        self.sinks: list[int] = []
        self.available = True
        self.gate = ServingPriorityGate(SharingLimits(1, 3, 1), resource_available=self.probe)
        self.budget = ToyBudgetSession(ToyExecutionBudget(max_training_updates=3), lambda: 0.0)
        self.cycle = PacketCycle(
            origin_ns=ORIGIN,
            deadline_ns=2700 * MS,
            now_ns=lambda: self.now,
            wait_until=self.wait,
            cancelled=lambda: False,
            gate=self.gate,
            budget=self.budget,
            train=self.sink,
        )

    def probe(self):
        self.probes.append(self.now)
        assert len(self.probes) <= 3
        return self.available

    def refuse(self):
        if self.reason == "paused":
            self.gate.pause()
        elif self.reason == "resource_unavailable":
            self.available = False
        else:
            assert self.reason == "serving_active"

    def wait(self, target):
        assert len(self.waits) < 9
        self.waits.append(target)
        self.now = target
        if self.gate.snapshot().active_serving_requests:
            # Each reader survives the first poll, then gets a release opportunity
            # 100 ms after the refusal, including the late label return.
            number = len(self.sinks) + 1
            assert target == (1237, 1887, 2537)[number - 1] * MS
            assert self.gate.snapshot().deferrals == (("serving_active", number),)
            self.check_paid(number - 1)
            if self.stop != number or self.reason != "serving_active":
                self.serving.close()
            if self.stop == number:
                self.refuse()
        return self.now

    def observe(self, number):
        assert number == len(self.sinks) + 1
        self.check_paid(number - 1)
        return Experience(
            f"packet-{number}",
            "pilot",
            (0, 24, 48)[number - 1],
            "pilot-base",
            np.full((4, 2), float(number)),
            "train",
            ExperiencePermissions(training=True),
        )

    def arrive(self, number):
        assert number == len(self.sinks) + 1
        self.now += 7 * MS
        if number == self.stop and self.direct:
            self.refuse()
        else:
            self.serving.enter_context(self.gate.serving())
        return LabelArrival(
            f"label-{number}",
            f"packet-{number}",
            "pilot",
            (2, 28, 54)[number - 1],
            "pilot-base",
            np.full((4, 1), float(number % 2)),
        )

    def sink(self, features, targets):
        previous = len(self.sinks)
        assert self.gate.snapshot().training_active
        assert self.budget.updates_completed == previous
        assert self.gate.snapshot().admitted_updates == previous + 1
        assert features.shape == (8, 2) and (features == previous + 1).all()
        assert targets.shape == (8, 1) and (targets == (previous + 1) % 2).all()
        self.sinks.append(self.now)
        return RESULT

    def check_paid(self, count):
        work = self.cycle.work
        snapshot = self.gate.snapshot()
        assert snapshot.admitted_updates == work.admitted == len(self.sinks) == count
        assert work.completed == self.budget.updates_completed == count
        assert work.sink_attempted == work.sink_returned == count
        assert work.restoration == RestorationWork(count, 8 * count, 192 * count, count, count)
        assert not snapshot.training_active
        assert tuple(row.update_number for row in work.applied) == (1, 2, 3)[:count]
        assert tuple(row.applied_at for row in work.applied) == (6, 32, 58)[:count]


@pytest.mark.parametrize(
    "stop,reason,direct",
    [
        (None, None, False),
        (2, "serving_active", False),
        (3, "serving_active", False),
        (2, "paused", False),
        (3, "resource_unavailable", False),
        (2, "resource_unavailable", True),
        (3, "paused", True),
    ],
)
def test_each_packet_has_its_own_serving_opportunity_and_shares_paid_work(
    monkeypatch, stop, reason, direct
):
    with ExitStack() as serving:
        lane = Lane(serving, stop, reason, direct)
        tiny_cycle(monkeypatch, lane.cycle)
        if stop is None:
            assert lane.cycle.run(lane.observe, lane.arrive) == lane.cycle.work.applied
        else:
            with pytest.raises(ValueError):
                lane.cycle.run(lane.observe, lane.arrive)

        paid = 3 if stop is None else stop - 1
        lane.check_paid(paid)
        work = lane.cycle.work
        seen = stop or 3
        waits = [1080, 1130, 1237, 1680, 1780, 1887, 2280, 2430, 2537]
        assert lane.waits == [stamp * MS for stamp in waits[: 3 * seen - int(direct)]]
        assert lane.sinks == [stamp * MS for stamp in (1237, 1887, 2537)[:paid]]
        expected_probes = lane.sinks.copy()
        if reason == "resource_unavailable":
            expected_probes.append(lane.waits[-1] + (7 * MS if direct else 0))
        assert lane.probes == expected_probes
        assert work.terminal and work.decisions == len(lane.waits)
        assert work.deferrals == len(lane.waits) - seen - paid
        denials = {"serving_active": seen - int(direct)}
        if reason is not None:
            denials[reason] = denials.get(reason, 0) + 1
        assert lane.gate.snapshot().deferrals == tuple(sorted(denials.items()))
        for timing in work.timings[:paid]:
            assert timing.first_deferred_reason == "serving_active"
            assert timing.second_deferred_reason is None
            assert timing.second_poll_return_ns == timing.deferred_wake_ns
        if stop is not None:
            timing = work.timings[stop - 1]
            assert timing.first_deferred_reason == (reason if direct else "serving_active")
            assert timing.second_deferred_reason == (None if direct else reason)
            assert timing.deferred_wake_ns == (None if direct else lane.waits[-1])
            assert timing.second_poll_return_ns == timing.deferred_wake_ns
            assert work.timings[stop:] == (PacketTiming(),) * (3 - stop)
