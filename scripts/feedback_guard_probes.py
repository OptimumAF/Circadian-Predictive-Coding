"""Meter two-row predictions on detached guard learners with one caller-supplied clock."""

from collections.abc import Callable
from typing import Any
from weakref import ref

import numpy as np

from scripts.feedback_train_blocks import Matrix
from scripts.long_feedback_schedule import SCHEDULE
from src.adapters.promotion_rejection_demo import _digest, _serialized
from src.app.promotion_guard_evaluation import PromotionGuardEvaluator
from src.core.learner_ports import NativeLearner, TrainingDiagnostic

_Learner = NativeLearner[Matrix, Matrix, Matrix, Any]
_LIMIT = 4 * SCHEDULE.costs.guards


def _valid(prediction: Matrix) -> bool:
    return (
        type(prediction) is np.ndarray
        and prediction.dtype == np.float64
        and prediction.shape == (2, 1)
        and bool(np.isfinite(prediction).all())
        and bool(((prediction >= 0.0) & (prediction <= 1.0)).all())
    )


class _ReadOnly:
    def __init__(self, learner: _Learner, owner: "GuardProbes") -> None:
        self.learner = learner
        self._owner = owner

    def predict(self, features: Matrix) -> Matrix:
        return self._owner._predict(self.learner, features)

    def restore_state(self, snapshot: Any) -> None:
        self.learner.restore_state(snapshot)

    def snapshot_state(self) -> Any:
        return self.learner.snapshot_state()

    def train_batch(self, features: Matrix, targets: Matrix) -> TrainingDiagnostic:
        raise RuntimeError("guard learners cannot train")


class GuardProbes:
    """One serial assessment owner's ports. Only a detached pair may be compared."""

    def __init__(
        self,
        *,
        build: Callable[[Any], _Learner],
        state_valid: Callable[[Any], bool],
        clock: Callable[[], float],
    ) -> None:
        if not callable(build):
            raise ValueError("expected a callable guard learner factory")
        self._build = build
        self._attempted = self._returned = 0
        self._first: ref[_ReadOnly] | None = None
        self.evaluator = PromotionGuardEvaluator[Matrix, Matrix, Matrix, Any](
            build_learner=self._wrap,
            utility=lambda prediction, target: float(1 - np.mean((prediction - target) ** 2)),
            actions=lambda prediction: tuple("1" if p >= 0.5 else "0" for p in prediction[:, 0]),
            state_valid=state_valid,
            prediction_valid=_valid,
            resource_bytes=lambda state: len(_serialized(state)),
            state_digest=_digest,
            clock=clock,
        )

    @property
    def attempted(self) -> int:
        return self._attempted

    @property
    def returned(self) -> int:
        return self._returned

    def _wrap(self, state: Any) -> _ReadOnly:
        # The evaluator builds actor, then candidate, before either restoration.
        # Compare the underlying ports while its actor proxy is still live.
        learner = self._build(state)
        actor = self._first() if self._first is not None else None
        if actor is not None and actor.learner is learner:
            raise ValueError("guard learners must be independent")

        wrapped = _ReadOnly(learner, self)
        self._first = ref(wrapped) if actor is None else None
        return wrapped

    def _predict(self, learner: _Learner, features: Matrix) -> Matrix:
        if self._attempted >= _LIMIT:
            raise RuntimeError("guard prediction allowance exhausted")
        self._attempted += 1
        result = learner.predict(features)
        self._returned += 1
        if not _valid(result):
            raise ValueError("expected two finite float64 binary probabilities")
        return result
