"""Invented TRAIN queue only. No models or retained study inputs."""

from dataclasses import replace

import pytest

from src.core.contextual_controller import ContextualChoice, choose_contextual
from src.core.reference_controller import (
    ArrivedTaskFeedback,
    ArrivedTrainingFeedback,
    ReferenceDecision,
    ReferenceObservation,
    ReferencePolicy,
    choose_reference,
)
from src.core.train_service_deadline import service_deadline


def packet(name="x", arrival=3, errors=1):
    return ArrivedTrainingFeedback("train", name, "actor", 0, arrival, errors, 3)


def guarded(obs, *, allowed=True, expiry=10):
    return service_deadline(
        obs,
        choose_contextual(ContextualChoice("wait", "wait"), obs),
        training_allowed=allowed,
        credit_expires_at=expiry,
    )


def test_age_follows_arrival_even_behind_another_head():
    queue = [packet()]
    seen = []
    budget = 2
    for tick in (3, 4, 5):
        if tick == 4:
            queue.append(packet("y", 4))
        obs = ReferenceObservation(tick, 6 - tick, len(queue), budget, "actor", queue[0])
        choice = guarded(obs)
        assert choice.original == ReferenceDecision("wait", "contextual_mistakes")
        seen.append((choice.sample_id, choice.age, choice.override))
        event = choice.simulate("applied" if choice.action_id == "wake1" else None)
        budget -= event.wake_charges
        if event.completed_updates:
            assert event.attempted_rows == 3
            assert queue.pop(0).sample_id == choice.sample_id
    assert seen == [("x", 0, False), ("x", 1, True), ("y", 1, True)]
    assert not queue and budget == 0


def test_age_does_not_grant_permission_or_credit():
    obs = ReferenceObservation(4, 1, 1, 1, "actor", packet())
    for decision, reason in (
        (guarded(obs, allowed=False), "training_denied"),
        (guarded(obs, expiry=4), "credit_expired"),
        (guarded(replace(obs, remaining_wake=0)), "credit_exhausted"),
        (guarded(replace(obs, feedback=packet(errors=0))), "policy"),
        (guarded(replace(obs, feedback=None, ready_updates=0)), "empty"),
    ):
        assert decision.reason == reason and not decision.override
        assert decision.credit_expired == (reason == "credit_expired")
        assert decision.simulate().wake_charges == 0
        with pytest.raises(ValueError):
            decision.simulate("applied")


def test_reference_wake_kept_but_cannot_bypass_expiry():
    obs = ReferenceObservation(4, 1, 1, 1, "actor", packet())
    original = choose_reference(ReferencePolicy("periodic", period=1), obs)
    active, expired = (
        service_deadline(obs, original, training_allowed=True, credit_expires_at=end)
        for end in (5, 4)
    )
    assert active.original == expired.original == ReferenceDecision("wake1", "periodic")
    assert active.action_id == "wake1" and not active.override
    assert expired.action_id == "wait" and expired.credit_expired


def test_single_deferred_attempt_and_uncertain_work_are_distinct():
    obs = ReferenceObservation(4, 1, 1, 1, "actor", packet())
    deferred = guarded(obs).simulate("serving_active")
    assert deferred.status == "deferred" and deferred.deferred_reason == "serving_active"
    assert deferred.decision.override and deferred.decision.action_id == "wake1"
    assert deferred.attempted_rows == deferred.wake_charges == deferred.completed_updates == 0
    failed = guarded(obs).simulate("return_unknown")
    assert failed.wake_charges == 1 and failed.attempted_rows == 3
    assert failed.completed_updates is None and failed.deferred_reason is None
    with pytest.raises(ValueError):
        guarded(obs).simulate()


def test_refuse_non_head_or_wrong_role_and_invalid_authority():
    obs = ReferenceObservation(4, 1, 1, 1, "actor", packet())
    for invalid in (
        replace(obs, ready_updates=0),
        replace(obs, feedback=None),
        replace(obs, feedback=ArrivedTaskFeedback("controller_train", "x", "actor", 0, 3, 1, 3)),
    ):
        with pytest.raises(ValueError):
            service_deadline(
                invalid,
                ReferenceDecision("wait", "test"),
                training_allowed=True,
                credit_expires_at=5,
            )
    with pytest.raises(ValueError):
        guarded(obs, expiry=True)
    with pytest.raises(ValueError):
        guarded(obs, allowed=1)
