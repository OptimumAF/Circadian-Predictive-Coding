"""Replaceable callbacks for the guarded writer's literal, manual-clock controls."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from scripts import feedback_train_blocks as blocks
from scripts.feedback_packet_cycle import GuardedCycle
from scripts.long_feedback_schedule import SCHEDULE
from src.app.resource_sharing import ServingPriorityGate
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.experience import AppliedExperience, Experience, ExperiencePermissions, LabelArrival
from src.core.learner_ports import TrainingDiagnostic
from src.core.resource_sharing import SharingLimits

ORIGIN = 1_000_000


def _observe(number: int) -> Experience[blocks.Matrix]:
    packet = SCHEDULE.packets[number - 1]
    return Experience(
        f"packet-{number}",
        "pilot",
        packet.observation_tick,
        "pilot-base",
        np.full((4, 2), float(number), dtype=np.float64),
        "train",
        ExperiencePermissions(training=True),
    )


def _arrive(number: int) -> LabelArrival[blocks.Matrix]:
    packet = SCHEDULE.packets[number - 1]
    return LabelArrival(
        f"label-{number}",
        f"packet-{number}",
        "pilot",
        packet.label_tick,
        "pilot-base",
        np.array([[0.0], [1.0], [0.0], [1.0]], dtype=np.float64),
    )


def _tiny_batch(
    meter: blocks.RestorationMeter,
    observed: blocks.ObservedRows,
    arrived: blocks.ArrivedRows,
    train: blocks.Train,
) -> TrainingDiagnostic:
    return meter._submit(observed, arrived, train, repeats=2)


class GuardedScenario:
    """Late dispatch lets each control wrap a single port after construction."""

    def __init__(self, **overrides: Any) -> None:
        self.now = ORIGIN
        self.observe: Callable[[int], Experience[blocks.Matrix]] = _observe
        self.arrive: Callable[[int], LabelArrival[blocks.Matrix]] = _arrive
        self.guard: Callable[[int], bool] = lambda number: True
        self.train: blocks.Train = lambda x, y: TrainingDiagnostic("scripted", 0.25)
        self.cancelled: Callable[[], bool] = lambda: False
        self.wait: Callable[[int], int] = self._advance

        ports: dict[str, Any] = {
            "origin_ns": ORIGIN,
            "deadline_ns": ORIGIN + SCHEDULE.publish_by_ns,
            "now_ns": lambda: self.now,
            "wait_until": lambda target: self.wait(target),
            "cancelled": lambda: self.cancelled(),
            "train": lambda x, y: self.train(x, y),
            "guard": lambda number: self.guard(number),
        }
        ports.update(overrides)
        if "gate" not in ports:
            ports["gate"] = ServingPriorityGate(
                SharingLimits(1, 512, 1), resource_available=lambda: True
            )
        if "budget" not in ports:
            ports["budget"] = ToyBudgetSession(
                ToyExecutionBudget(max_training_updates=512), lambda: self.now / 1e9
            )
        self.gate: ServingPriorityGate = ports["gate"]
        self.budget: ToyBudgetSession = ports["budget"]
        self.cycle = GuardedCycle(**ports)

    def _advance(self, target: int) -> int:
        self.now = max(self.now, target)
        return self.now

    def run(self) -> tuple[AppliedExperience, ...]:
        return self.cycle.run(lambda n: self.observe(n), lambda n: self.arrive(n))


def make_guarded(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> GuardedScenario:
    """Keep the real debit and copy boundary with just two repeats per block."""
    monkeypatch.setattr(blocks.RestorationMeter, "train_batch", _tiny_batch)
    return GuardedScenario(**overrides)
