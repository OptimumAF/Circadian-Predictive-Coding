"""One clean three-delay schedule with invented values, a manual clock and inert sink."""

import numpy as np
from guarded_cycle_fixtures import ORIGIN, make_guarded

from scripts.feedback_guard_meter import GuardWork
from scripts.feedback_packet_writer import PacketTiming
from scripts.feedback_train_blocks import RestorationWork
from src.core.experience import AppliedExperience
from src.core.learner_ports import TrainingDiagnostic

_MS = 1_000_000


def test_guarded_clean_cycle_waits_for_each_checked_commit_and_only_recommends_at_512(monkeypatch):
    lane = make_guarded(monkeypatch)
    cycle = lane.cycle
    fresh = cycle.guards
    wait, observe, arrive, train = lane.wait, lane.observe, lane.arrive, lane.train
    targets: list[int] = []
    timings: list[PacketTiming] = []
    updates: list[AppliedExperience] = []
    decisions: list[bool] = []
    checked: list[int] = []
    phase = "start"

    def wait_until(target):
        nonlocal phase
        index, label = divmod(len(targets), 2)
        assert index < 512
        assert lane.budget.updates_completed == index
        if label:
            assert phase == "observed"
            # The gap starts after observation, including a late start and copy.
            assert target == lane.now + (50, 100, 150)[index % 3] * _MS
            phase = "label"
        else:
            assert phase == "start"
            assert target == ORIGIN + (80 + 600 * index) * _MS
            assert cycle.guards.recommendation is None
            assert len(checked) == index // 8
            phase = "wake"
        targets.append(target)
        wake = wait(target)
        assert wake == lane.now
        lane.now += (5 if label else 3) * _MS
        return lane.now

    def observation(number):
        nonlocal phase
        assert phase == "wake" and number == len(updates) + 1
        assert cycle.work.decisions == 2 * number - 1
        packet = observe(number)
        lane.now += 11 * _MS
        phase = "observed"
        return packet

    def arrival(number):
        nonlocal phase
        assert phase == "label" and number == len(updates) + 1
        event = arrive(number)
        lane.now += 2 * _MS
        phase = "arrived"
        return event

    def sink(x, y):
        nonlocal phase
        assert phase == "arrived" and len(updates) < 512
        i = len(updates) + 1
        assert lane.gate.snapshot().training_active
        assert (x == i).all() and x.shape == (8, 2)
        assert y.shape == (8, 1) and np.array_equal(y[:, 0], (0.0, 1.0) * 4)
        result = train(x, y)
        assert result == TrainingDiagnostic("scripted", 0.25)
        lane.now += 4 * _MS
        observed = 24 * (i - 1)
        label = observed + (2, 4, 6)[(i - 1) % 3]
        updates.append(
            AppliedExperience(
                f"packet-{i}",
                "pilot",
                f"label-{i}",
                "pilot-base",
                "pilot-new",
                observed,
                label,
                label,
                i,
                result,
            )
        )
        assert lane.now == targets[-1] + 11 * _MS
        returned = targets[-1] - (50, 100, 150)[(i - 1) % 3] * _MS
        timings.append(
            PacketTiming(
                observation_wake_ns=returned - 11 * _MS,
                observation_return_ns=returned,
                label_wake_ns=targets[-1] + 5 * _MS,
                first_poll_return_ns=lane.now,
            )
        )
        phase = "guard" if i % 8 == 0 else "start"
        return result

    def guard(number):
        nonlocal phase
        assert phase == "guard" and number == len(updates) == 8 * (len(decisions) + 1)
        work = cycle.work
        assert work.decisions == 2 * number and work.deferrals == 0
        assert work.applied == tuple(updates) and work.timings[number - 1] == timings[-1]
        assert lane.budget.updates_completed == work.admitted == work.completed == number
        assert work.sink_attempted == work.sink_returned == number
        assert not lane.gate.snapshot().training_active
        assert cycle.guards == GuardWork(
            number // 8, len(decisions), tuple(decisions), tuple(checked), None
        )
        # A slow synchronous guard delays the next observation, never its original target.
        lane.now += 610 * _MS
        if number == 512:
            lane.now = ORIGIN + 311_000 * _MS - 1
        decisions.append(number % 16 == 0)
        checked.append(lane.now)
        phase = "start"
        return decisions[-1]

    lane.wait, lane.observe, lane.arrive, lane.train = wait_until, observation, arrival, sink
    lane.guard = guard
    applied = lane.run()
    work = cycle.work
    assert phase == "start" and len(targets) == 1024
    assert len(updates) == 512 and applied == work.applied == tuple(updates)
    assert work.timings == tuple(timings)
    assert work.terminal and work.decisions == 1024 and work.deferrals == 0
    assert work.restoration == RestorationWork(512, 4096, 98_304, 512, 512)
    assert lane.gate.snapshot().admitted_updates == 512 and lane.gate.snapshot().deferrals == ()
    assert lane.budget.replay_examples_completed == 0
    assert fresh == GuardWork(0, 0, (), (), None)
    assert len(checked) == 64 and checked[-1] == ORIGIN + 311_000 * _MS - 1
    assert cycle.guards == GuardWork(64, 64, (False, True) * 32, tuple(checked), True)
    assert cycle.guards.recommendation is True
