"""Serve predictions from one independently verified coupled checkpoint."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.adapters.coupled_checkpoint_codec import CoupledCheckpointCodec
from src.core.checkpoint_codec import CodecBinding, CodecLimits
from src.core.coupled_energy import Array, CoupledParameters, predict_coupled
from src.infra.checkpoint_files import BoundedCheckpointFileStore


PREDICTION_ROWS = 128


def prediction_feature_limit(limits: CodecLimits) -> int:
    if (
        type(limits) is not CodecLimits
        or type(limits.max_dimension) is not int
        or limits.max_dimension <= 0
    ):
        raise ValueError("prediction requires a positive checkpoint feature bound")
    return limits.max_dimension


def validate_prediction_batch(features: Array, max_dimension: int) -> None:
    if (
        type(features) is not np.ndarray
        or features.dtype != np.float64
        or features.ndim != 2
        or not 1 <= len(features) <= PREDICTION_ROWS
        or not 1 <= features.shape[1] <= max_dimension
        or not np.isfinite(features).all()
    ):
        raise ValueError("prediction requires a bounded finite float64 feature batch")


@dataclass(frozen=True)
class BoundCoupledPredictor:
    """Hold only decoded prediction parameters and their verified file identity."""

    checkpoint_sha256: str
    _parameters: CoupledParameters

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        binding: CodecBinding,
        expected_sha256: str,
        limits: CodecLimits,
    ) -> "BoundCoupledPredictor":
        prediction_feature_limit(limits)
        store = BoundedCheckpointFileStore(path, CoupledCheckpointCodec())
        parameters = store.load(
            binding=binding, expected_sha256=expected_sha256, limits=limits
        ).parameters
        # The decoder owns these arrays. Freeze them in place and discard wake state.
        for array in (
            *parameters.hidden_weights,
            *parameters.hidden_biases,
            parameters.output_weight,
            parameters.output_bias,
        ):
            array.setflags(write=False)
        return cls(expected_sha256, parameters)

    @property
    def input_width(self) -> int:
        return int(self._parameters.hidden_weights[0].shape[0])

    def predict(self, features: Array) -> Array:
        validate_prediction_batch(features, self.input_width)
        if features.shape[1] != self.input_width:
            raise ValueError("feature width differs from the decoded checkpoint")
        return predict_coupled(self._parameters, features)
