"""Invented TRAIN decisions with admission scripted separately from selection."""

from typing import get_args

import pytest

from src.core.reference_controller import (
    ArrivedTrainingFeedback,
    ReferenceDecision,
    ReferenceObservation,
)
from src.core.resource_sharing import DeferReason
from src.core.train_service_deadline import SimulatedService, service_deadline


def _head(tick: int) -> ReferenceObservation:
    feedback = ArrivedTrainingFeedback("train", "head", "actor", 0, 3, 1, 3)
    return ReferenceObservation(tick, 2, 1, 1, "actor", feedback)


@pytest.mark.parametrize("reason", get_args(DeferReason))
def test_gate_deferral_keeps_the_deadline_override_without_spending_credit(reason: str) -> None:
    original = ReferenceDecision("wait", "contextual_mistakes")
    decision = service_deadline(_head(4), original, training_allowed=True, credit_expires_at=5)
    event = decision.simulate(reason)

    assert event.decision is decision and decision.original is original
    assert (decision.action_id, decision.reason, decision.override) == ("wake1", "deadline", True)
    assert (decision.sample_id, decision.age, decision.remaining_wake) == ("head", 1, 1)
    assert event == SimulatedService(decision, "deferred", reason, 0, 0, 0)


def test_pause_after_policy_wake_is_an_uncharged_deferral() -> None:
    original = ReferenceDecision("wake1", "periodic")
    decision = service_deadline(_head(3), original, training_allowed=True, credit_expires_at=5)
    assert decision.action_id == "wake1" and not decision.override
    assert decision.simulate("paused") == SimulatedService(decision, "deferred", "paused", 0, 0, 0)


@pytest.mark.parametrize("allowed", [False, True])
def test_wait_has_no_admission_even_if_owner_pauses(allowed: bool) -> None:
    original = ReferenceDecision("wait", "contextual_mistakes")
    head = _head(3 if allowed else 4)
    decision = service_deadline(head, original, training_allowed=allowed, credit_expires_at=5)
    assert decision.reason == ("policy" if allowed else "training_denied")
    assert decision.simulate() == SimulatedService(decision, "wait", None, 0, 0, 0)
    with pytest.raises(ValueError):
        decision.simulate("paused")


def test_unknown_wake_outcome_is_not_a_gate_deferral() -> None:
    original = ReferenceDecision("wake1", "periodic")
    decision = service_deadline(_head(4), original, training_allowed=True, credit_expires_at=5)
    with pytest.raises(ValueError):
        decision.simulate("paused_elsewhere")
