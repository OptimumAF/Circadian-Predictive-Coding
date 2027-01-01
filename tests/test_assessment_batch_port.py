"""Read fixed synthetic predictions at the scoring boundary without opening any study."""

import ast
from dataclasses import dataclass
from math import log
from pathlib import Path
from typing import Any, get_type_hints

import numpy as np
from numpy.typing import NDArray
import pytest

from src.app import continual_trigger_replay_outcomes as replay
from src.app import sleep_trigger_comparison as sleep
from src.app import structural_rank_comparison as rank
from src.app.continual_trigger_replay_schedule import fixed_trigger_replay_manifest
from src.app.continual_trigger_replay_training_study import (
    TRIGGER_REPLAY_TRAINING_STUDY_PROTOCOL,
    continual_config_digest,
)
from src.core import assessment_roles
from src.core.assessment_roles import AssessmentBatch
from src.core.training_roles import TrainingBatch
from src.infra.datasets import LabeledData


def test_scorers_resolve_only_the_assessment_contract():
    for module in (assessment_roles, rank, sleep, replay):
        assert module.__file__ is not None
        for node in ast.walk(ast.parse(Path(module.__file__).read_bytes())):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "src.infra.datasets"
                assert not any(alias.name == "LabeledData" for alias in node.names)
            if isinstance(node, ast.Import):
                assert not any(alias.name == "src.infra.datasets" for alias in node.names)

    assert all(
        member.fset is None
        for member in vars(AssessmentBatch).values()
        if isinstance(member, property)
    )
    assert AssessmentBatch is not TrainingBatch
    assert TrainingBatch not in AssessmentBatch.__mro__
    assert AssessmentBatch not in TrainingBatch.__mro__
    assert {
        name for name, value in vars(AssessmentBatch).items() if isinstance(value, property)
    } == {"input", "target"}
    for function, names in (
        (rank._accuracy, ("batch",)),
        (sleep._score, ("batch",)),
        (replay._score, ("batch",)),
        (replay._score_method, ("final_a", "final_b")),
    ):
        hints = get_type_hints(function)
        assert all(hints[name] is AssessmentBatch for name in names)


@dataclass(frozen=True)
class _Rows:
    input: NDArray[np.float64]
    target: NDArray[np.float64]


class _FixedPredictions:
    def __init__(self, expected: NDArray[np.float64], predictions: NDArray[np.float64]):
        self.expected = expected
        self.predictions = predictions

    def predict_proba(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        assert features is self.expected
        return self.predictions


@pytest.mark.parametrize("carrier", [LabeledData, _Rows])
def test_original_values_aliasing_and_binary_score_rules(carrier: type[LabeledData] | type[_Rows]):
    # Synthetic literals exercise both clipping limits and the inclusive
    # 0.5 threshold. No phase builder, model implementation or source is used.
    features = np.zeros((4, 2))
    targets = np.asarray([[0.0], [1.0], [1.0], [0.0]])
    predictions = np.asarray([[0.0], [0.5], [1.0], [0.75]])
    features.flags.writeable = targets.flags.writeable = predictions.flags.writeable = False
    batch: AssessmentBatch = carrier(features, targets)
    stub: Any = _FixedPredictions(features, predictions)
    assert rank._accuracy(stub, "numpy", batch) == 0.75
    expected = (0.75, (-2 * log(1.0 - 1e-8) - log(0.5) - log(0.25)) / 4)
    assert sleep._score(stub, batch) == pytest.approx(expected, abs=1e-15, rel=0)
    assert replay._score(stub, batch) == pytest.approx(expected, abs=1e-15, rel=0)
    assert batch.input is features and batch.target is targets


@pytest.mark.parametrize("predictions", [np.zeros(2), np.asarray([[0.0], [np.nan]])])
def test_v14_still_rejects_invalid_predictions(predictions):
    batch = _Rows(np.zeros((2, 2)), np.zeros((2, 1)))
    stub: Any = _FixedPredictions(batch.input, predictions)
    with pytest.raises(ValueError, match="v14 final prediction"):
        replay._score(stub, batch)


def test_incomplete_v14_study_stops_before_release(monkeypatch):
    manifest = fixed_trigger_replay_manifest()
    empty = replay.TriggerReplayTrainingStudy(
        TRIGGER_REPLAY_TRAINING_STUDY_PROTOCOL,
        manifest,
        continual_config_digest(manifest, manifest.seeds),
        (),
    )

    def forbidden(*args):
        raise AssertionError("incomplete study advanced beyond preflight")

    monkeypatch.setattr(replay, "_release_all_final_roles", forbidden)
    monkeypatch.setattr(replay, "_score_trial", forbidden)
    with pytest.raises(ValueError, match="study identity or cells"):
        replay.score_trigger_replay_training_study(empty)
