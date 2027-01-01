"""An original replay schedule must explain even a sparse receipt history."""

from types import SimpleNamespace

import pytest

from src.app import clm_replay_candidate as replay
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


class _ReachedFeatures(Exception):
    """Stop before any inspection of feature values."""


def _admit(monkeypatch, limit, updates, examples, original):
    identity = FrozenEncoderIdentity("invented", "r1", "r1", "last", "rows", 2)
    source = SimpleNamespace(
        identity=identity,
        policy=CLMHeadPolicy(2, limit, max_rows=4),
        completed_updates=updates,
        training_examples=examples,
        generation=updates,
        work={},
    )
    states = object()
    experience = Experience(
        "item",
        "episode",
        0,
        "actor",
        FrozenEmbeddingBatch(identity, states, object()),
        "train",
        ExperiencePermissions(training=True, replay=True),
    )
    label = LabelArrival("event", "item", "episode", 1, "actor", CLMTargets((0, 1)))
    receipt = AppliedExperience(
        "item",
        "episode",
        "event",
        "actor",
        "original",
        0,
        1,
        2,
        original,
        TrainingDiagnostic(replay.OBJECTIVE, 0.5),
    )
    history = (replay.CLMReplayRecord(experience, label, receipt, "v2"),)
    report: dict[str, object] = {}
    budget = ToyBudgetSession(ToyExecutionBudget(max_training_updates=1), lambda: 0.0)
    replay_budget = ToyBudgetSession(ToyExecutionBudget(max_replay_examples=2), lambda: 0.0)

    def stop(value, shape):
        assert value is states and shape == (2, 2)
        raise _ReachedFeatures

    def forbidden(*args, **kwargs):
        pytest.fail("crossed the admission boundary")

    monkeypatch.setattr(replay, "_tensor_traits", stop)
    try:
        replay.run_clm_replay_candidate(
            source,
            history,
            (0,),
            FrozenChoiceBatch(identity, object(), object()),
            report,
            policy=CLMHeadPolicy(2, 1, max_rows=4, max_restores=0),
            source_version="original",
            current_policy="v2",
            at=2,
            candidate_factory=forbidden,
            budget=budget,
            replay_budget=replay_budget,
            before_step=forbidden,
            save=forbidden,
        )
    finally:
        assert report == {}
        assert budget.updates_completed == replay_budget.replay_examples_completed == 0


@pytest.mark.parametrize("original", [1, 4])
def test_sparse_rows_can_balance_despite_an_impossible_source_schedule(monkeypatch, original):
    # One supplied pair plus three omitted pairs accounts for all eight examples.
    with pytest.raises(ValueError, match="^original replay source exceeds update schedule$"):
        _admit(monkeypatch, limit=3, updates=4, examples=8, original=original)


@pytest.mark.parametrize("updates, examples", [(4.0, 8), (4, 8.0)])
def test_source_count_types_are_checked_before_the_schedule(monkeypatch, updates, examples):
    with pytest.raises(ValueError, match="^original replay source counts must be native integers$"):
        _admit(monkeypatch, limit=3, updates=updates, examples=examples, original=1)


@pytest.mark.parametrize("limit", [3, 4])
def test_source_at_its_limit_can_reach_features_with_a_shorter_child_plan(monkeypatch, limit):
    with pytest.raises(_ReachedFeatures):
        _admit(monkeypatch, limit=limit, updates=limit, examples=2 * limit, original=limit)
