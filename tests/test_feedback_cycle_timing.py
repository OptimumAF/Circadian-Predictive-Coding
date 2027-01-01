"""Three invented TRAIN packets on one manual clock with a bounded copy seam."""

import numpy as np
import pytest

from scripts import feedback_train_blocks as blocks
from scripts.feedback_packet_cycle import PacketCycle
from scripts.feedback_packet_writer import PacketTiming
from src.app.resource_sharing import ServingPriorityGate
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.experience import AppliedExperience, Experience, ExperiencePermissions, LabelArrival
from src.core.learner_ports import TrainingDiagnostic
from src.core.resource_sharing import SharingLimits

_MS = 1_000_000


def tiny_cycle(monkeypatch, cycle):
    """Permit at most three two-repeat debits and check payment before each allocation."""
    original = blocks._expand
    debits = expansions = 0

    def submit(meter, observed, arrived, train):
        nonlocal debits
        assert debits < 3 and expansions == 2 * debits
        debits += 1
        return meter._submit(observed, arrived, train, repeats=2)

    def expand(block, repeats):
        nonlocal expansions
        assert expansions < 6 and repeats == 2
        assert block.shape == ((4, 1) if expansions % 2 else (4, 2))
        assert cycle.work.restoration == blocks.RestorationWork(
            debits, 8 * debits, 192 * debits, debits - 1, debits - 1
        )
        expansions += 1
        return original(block, repeats)

    monkeypatch.setattr(blocks, "_expand", expand)
    monkeypatch.setattr(blocks.RestorationMeter, "train_batch", submit)


# For each packet: scheduled observation, actual wake, observation return,
# label target, actual label wake, sink entry, first poll return. Absolute ms.
_ON_TIME = (
    (1080, 1080, 1080, 1130, 1130, 1130, 1130),
    (1680, 1680, 1680, 1780, 1780, 1780, 1780),
    (2280, 2280, 2280, 2430, 2430, 2430, 2430),
)
_LATE = (
    (1080, 1096, 1103, 1153, 1156, 1167, 1699),
    (1680, 1699, 1703, 1803, 1810, 1820, 2401),
    (2280, 2417, 2427, 2577, 2581, 2587, 2591),
)


@pytest.mark.parametrize("script", [_ON_TIME, _LATE], ids=["punctual", "past_next_observation"])
def test_release_floors_share_the_original_deadline_and_update_ledger(monkeypatch, script):
    now = 1000 * _MS
    gate = ServingPriorityGate(SharingLimits(1, 3, 1), resource_available=lambda: True)
    budget = ToyBudgetSession(ToyExecutionBudget(max_training_updates=3), lambda: now / 1e9)
    calls: list[tuple[str, int]] = []
    waits: list[int] = []
    sources: list[blocks.Matrix] = []
    ticks = ((0, 2), (24, 28), (48, 54))

    def stamp():
        nonlocal now
        sampled = now
        if calls and calls[-1][0] == "observe" and len(waits) % 2:
            # One clock read separates observation construction from inbox storage.
            now = script[calls[-1][1] - 1][2] * _MS
        return sampled

    def wait(target):
        nonlocal now
        assert len(waits) < 6
        packet, phase = divmod(len(waits), 2)
        due, wake, _, release, label, _, _ = script[packet]
        assert target == (release if phase else due) * _MS
        # The original due time may already have passed when a prior sink returns.
        assert budget.updates_completed == packet
        if phase:
            assert calls[-1] == ("observe", packet + 1)
            sources[packet].fill(-99.0)
        waits.append(target)
        now = (label if phase else wake) * _MS
        return now

    def observe(number):
        nonlocal now
        assert type(number) is int and number == len(sources) + 1
        assert len(waits) == 2 * number - 1
        assert now == script[number - 1][1] * _MS
        calls.append(("observe", number))
        sources.append(np.full((4, 2), float(number), dtype=np.float64))
        wake, observed = script[number - 1][1:3]
        now = max(wake, observed - 1) * _MS
        return Experience(
            f"packet-{number}",
            "pilot",
            ticks[number - 1][0],
            "pilot-base",
            sources[-1],
            "train",
            ExperiencePermissions(training=True),
        )

    def arrive(number):
        nonlocal now
        assert type(number) is int and number == len(sources)
        assert len(waits) == 2 * number
        assert now == script[number - 1][4] * _MS
        assert cycle.work.decisions == 2 * number - 1
        assert gate.snapshot().admitted_updates == number - 1
        calls.append(("arrive", number))
        now = script[number - 1][5] * _MS
        return LabelArrival(
            f"label-{number}",
            f"packet-{number}",
            "pilot",
            ticks[number - 1][1],
            "pilot-base",
            np.full((4, 1), float(number % 2), dtype=np.float64),
        )

    def sink(x, y):
        nonlocal now
        number = budget.updates_completed + 1
        assert gate.snapshot().training_active and now == script[number - 1][5] * _MS
        assert x.shape == (8, 2) and (x == number).all()
        assert y.shape == (8, 1) and (y == number % 2).all()
        calls.append(("sink", number))
        now = script[number - 1][6] * _MS
        return TrainingDiagnostic("scripted", number / 4)

    cycle = PacketCycle(
        origin_ns=now,
        deadline_ns=script[-1][6] * _MS + 1,
        now_ns=stamp,
        wait_until=wait,
        cancelled=lambda: False,
        gate=gate,
        budget=budget,
        train=sink,
    )
    tiny_cycle(monkeypatch, cycle)
    fresh = cycle.work
    applied = cycle.run(observe, arrive)
    work = cycle.work

    assert calls == [(phase, i) for i in (1, 2, 3) for phase in ("observe", "arrive", "sink")]
    assert len(waits) == 6 and now == script[-1][6] * _MS
    assert fresh.timings == (PacketTiming(),) * 3 and not fresh.terminal
    assert work.terminal and work.decisions == 6 and work.deferrals == 0
    assert gate.snapshot().admitted_updates == work.admitted == budget.updates_completed == 3
    assert not gate.snapshot().training_active and budget.replay_examples_completed == 0
    assert work.completed == work.sink_attempted == work.sink_returned == 3
    assert work.restoration == blocks.RestorationWork(3, 24, 576, 3, 3)
    assert work.timings == tuple(
        PacketTiming(
            observation_wake_ns=wake * _MS,
            observation_return_ns=observed * _MS,
            label_wake_ns=label * _MS,
            first_poll_return_ns=returned * _MS,
        )
        for _, wake, observed, _, label, _, returned in script
    )
    expected = tuple(
        AppliedExperience(
            f"packet-{i}",
            "pilot",
            f"label-{i}",
            "pilot-base",
            "pilot-new",
            observation,
            label,
            label,
            i,
            TrainingDiagnostic("scripted", i / 4),
        )
        for i, (observation, label) in enumerate(ticks, 1)
    )
    assert applied == work.applied == expected
