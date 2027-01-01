"""Literal admission checks that stop before a replay learner can be built."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.app.clm_replay_candidate import OBJECTIVE, CLMReplayRecord, run_clm_replay_candidate
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.clm_head import (
    CLMHeadPolicy,
    CLMTargets,
    FrozenChoiceBatch,
    FrozenEmbeddingBatch,
    FrozenEncoderIdentity,
)
from src.core.experience import AppliedExperience, Experience, ExperiencePermissions, LabelArrival
from src.core.learner_ports import TrainingDiagnostic


def origin(episode, event, update, batch, *, applied_at=6):
    # Both records can share a sample name, actor, tick, feature payload and loss.
    source = Experience(
        "sample",
        episode,
        4,
        "actor",
        batch,
        "train",
        ExperiencePermissions(training=True, replay=True),
    )
    label = LabelArrival(event, source.sample_id, episode, 5, "actor", CLMTargets((0, 1)))
    receipt = AppliedExperience(
        source.sample_id,
        episode,
        event,
        "actor",
        "original",
        4,
        5,
        applied_at,
        update,
        TrainingDiagnostic(OBJECTIVE, 0.5),
    )
    return CLMReplayRecord(source, label, receipt, "v2")


@pytest.fixture
def admission():
    identity = FrozenEncoderIdentity("literal", "r1", "r1", "last", "fixture", 2)
    value = Mock(
        dtype="torch.float32",
        device=SimpleNamespace(type="cpu"),
        layout="torch.strided",
        shape=(2, 2),
        _version=0,
    )
    value.isfinite.return_value.all.return_value.item.return_value = True
    value.data_ptr.return_value = 42
    batch = FrozenEmbeddingBatch(identity, value, value)
    return dict(
        source=SimpleNamespace(
            identity=identity,
            policy=CLMHeadPolicy(2, 12),
            completed_updates=12,
            training_examples=24,
            generation=12,
            work={},
        ),
        readout=FrozenChoiceBatch(identity, value, value),
        plan=(1, 1, 1),
        report={},
        policy=CLMHeadPolicy(2, 3, max_restores=0),
        source_version="original",
        current_policy="v2",
        at=6,
        candidate_factory=Mock(side_effect=RuntimeError("factory sentinel")),
        before_step=Mock(),
        save=Mock(),
        budget=ToyBudgetSession(ToyExecutionBudget(max_training_updates=3), lambda: 0.0),
        replay_budget=ToyBudgetSession(ToyExecutionBudget(max_replay_examples=6), lambda: 0.0),
    ), batch


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "event, update, first_tick, reason",
    [
        ("first", 9, 6, "event ID"),
        ("second", 5, 6, "update number"),
        ("second", 9, 7, "application tick"),
    ],
)
def test_refuses_inconsistent_original_receipts_before_reading_any_features(
    admission, reverse, event, update, first_tick, reason
):
    options, batch = admission
    options["at"] = 7
    pair = (
        origin("A", "first", 5, batch, applied_at=first_tick),
        origin("B", event, update, batch),
    )
    with pytest.raises(ValueError, match=reason):
        run_clm_replay_candidate(history=pair[::-1] if reverse else pair, **options)

    batch.states.isfinite.assert_not_called()
    batch.states.data_ptr.assert_not_called()
    options["save"].assert_not_called()
    options["before_step"].assert_not_called()
    options["candidate_factory"].assert_not_called()
    assert options["report"] == {}
    for session in (options["budget"], options["replay_budget"]):
        assert session.updates_completed == session.replay_examples_completed == 0


@pytest.mark.parametrize("second_tick", [6, 7])
def test_accepts_sparse_reversed_receipts_and_repeated_plan_indices(admission, second_tick):
    options, batch = admission
    options["at"] = second_tick
    history = (
        origin("B", "second", 9, batch, applied_at=second_tick),
        origin("A", "first", 5, batch),
    )
    with pytest.raises(RuntimeError, match="factory sentinel"):
        run_clm_replay_candidate(history=history, **options)

    options["candidate_factory"].assert_called_once()
    assert options["report"]["plan"] == [1, 1, 1]
    assert [item["receipt"]["update_number"] for item in options["report"]["origins"]] == [9, 5]
    assert options["report"]["complete"] is False
    assert (
        options["budget"].updates_completed
        == options["replay_budget"].replay_examples_completed
        == 0
    )


@pytest.mark.parametrize("field", ["event_id", "update_number"])
def test_feature_inspection_cannot_reassign_a_later_origin(admission, field):
    options, batch = admission
    first, second = origin("A", "first", 5, batch), origin("B", "second", 9, batch)

    def mutate_later_record():
        # Simulate an opaque feature value changing a later, already checked receipt.
        if field == "event_id":
            object.__setattr__(second.label, field, first.label.event_id)
        object.__setattr__(second.receipt, field, getattr(first.receipt, field))
        return SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: True))

    batch.states.isfinite.side_effect = mutate_later_record
    with pytest.raises(ValueError, match="history, owner, consent or receipt changed"):
        run_clm_replay_candidate(history=(first, second), **options)

    assert options["report"] == {}
    options["save"].assert_not_called()
    options["before_step"].assert_not_called()
    options["candidate_factory"].assert_not_called()
    assert options["budget"].updates_completed == 0
    assert options["replay_budget"].replay_examples_completed == 0
