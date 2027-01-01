"""Impossible original row counts must stop at metadata admission."""

from types import SimpleNamespace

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


class _Sealed:
    def __getattribute__(self, name):
        raise AssertionError("feature inspected before reconciling original rows")


def _origin(name, update, width, batch):
    experience = Experience(
        name,
        "episode",
        0,
        "actor",
        batch,
        "train",
        ExperiencePermissions(training=True, replay=True),
    )
    label = LabelArrival(name, name, "episode", 1, "actor", CLMTargets(tuple(range(width))))
    receipt = AppliedExperience(
        name,
        "episode",
        name,
        "actor",
        "original",
        0,
        1,
        2,
        update,
        TrainingDiagnostic(OBJECTIVE, 0.5),
    )
    return CLMReplayRecord(experience, label, receipt, "v2")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "updates, examples, widths",
    [
        (2, 5, (2, 2)),  # No omitted commit can explain one extra example.
        (2, 5, (3, 3)),  # Complete receipts exceed the ledger by one.
        (12, 24, (2, 3)),  # Ten omitted commits need at least 20 rows, leaving only 19.
        (12, 47, (4, 2)),  # Ten omitted commits can use at most 40 rows, leaving 41.
    ],
)
def test_impossible_original_rows_refused_before_feature_access(updates, examples, widths, reverse):
    identity = FrozenEncoderIdentity("literal", "r1", "r1", "last", "rows", 2)
    sealed = _Sealed()
    batch = FrozenEmbeddingBatch(identity, sealed, sealed)
    history = (_origin("first", 1, widths[0], batch), _origin("last", updates, widths[1], batch))
    if reverse:
        history = history[::-1]
    source = SimpleNamespace(
        identity=identity,
        policy=CLMHeadPolicy(2, updates, max_rows=4),
        completed_updates=updates,
        training_examples=examples,
        generation=updates,
        work={},
    )
    budget = ToyBudgetSession(ToyExecutionBudget(max_training_updates=3), lambda: 0.0)
    replay = ToyBudgetSession(
        ToyExecutionBudget(max_replay_examples=3 * len(history[0].label.targets.group_codes)),
        lambda: 0.0,
    )
    report: dict[str, object] = {}

    def forbidden(*args, **kwargs):
        raise AssertionError("candidate boundary reached")

    # The unselected origin is still part of the supplied original history.
    with pytest.raises(ValueError, match="original replay rows disagree with source totals"):
        run_clm_replay_candidate(
            source,
            history,
            (0, 0, 0),
            FrozenChoiceBatch(identity, sealed, sealed),
            report,
            policy=CLMHeadPolicy(2, 3, max_rows=4, max_restores=0),
            source_version="original",
            current_policy="v2",
            at=2,
            candidate_factory=forbidden,
            budget=budget,
            replay_budget=replay,
            before_step=forbidden,
            save=forbidden,
        )
    assert report == {}
    for session in (budget, replay):
        assert session.updates_completed == session.replay_examples_completed == 0
