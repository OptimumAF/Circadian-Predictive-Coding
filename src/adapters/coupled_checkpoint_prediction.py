"""Serve predictions from one independently verified coupled checkpoint."""

from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np

from src.adapters.coupled_checkpoint_codec import CoupledCheckpointCodec
from src.core.checkpoint_codec import CodecBinding, CodecLimits, require_codec_digest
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

    @property
    def output_width(self) -> int:
        return int(self._parameters.output_bias.shape[1])

    def predict(self, features: Array) -> Array:
        validate_prediction_batch(features, self.input_width)
        if features.shape[1] != self.input_width:
            raise ValueError("feature width differs from the decoded checkpoint")
        return predict_coupled(self._parameters, features)


@dataclass(frozen=True)
class CheckpointGeneration:
    generation: int
    checkpoint_sha256: str


@dataclass(frozen=True)
class CheckpointPrediction:
    identity: CheckpointGeneration
    probabilities: Array


class ReloadableCoupledPredictor:
    """Serve and atomically replace one bound, target-free checkpoint in-process."""

    def __init__(
        self,
        path: Path,
        *,
        binding: CodecBinding,
        expected_sha256: str,
        limits: CodecLimits,
    ) -> None:
        self._active = BoundCoupledPredictor.load(
            path, binding=binding, expected_sha256=expected_sha256, limits=limits
        )
        self._binding = CodecBinding(binding.source_sha256, binding.policy_sha256)
        self._limits = CodecLimits(
            limits.max_encoded_bytes,
            limits.max_array_bytes,
            limits.max_layers,
            limits.max_dimension,
        )
        self._generation = 0
        self._previous: BoundCoupledPredictor | None = None
        self._state = Lock()
        self._prepare = Lock()

    @property
    def current(self) -> CheckpointGeneration:
        with self._state:
            return CheckpointGeneration(self._generation, self._active.checkpoint_sha256)

    def predict(self, features: Array) -> CheckpointPrediction:
        with self._state:
            pinned = self._active
            identity = CheckpointGeneration(self._generation, pinned.checkpoint_sha256)
        return CheckpointPrediction(identity, pinned.predict(features))

    def _require_generation(self, expected: int) -> None:
        if type(expected) is not int or expected < 0 or expected != self._generation:
            raise ValueError("checkpoint request requires the exact active generation")

    def reload(
        self, path: Path, *, expected_generation: int, expected_sha256: str
    ) -> CheckpointGeneration:
        """Verify one candidate off the reader lock, then publish if it is current."""
        require_codec_digest(expected_sha256)
        if not self._prepare.acquire(blocking=False):
            raise ValueError("another checkpoint preparation is already in progress")
        try:
            with self._state:
                self._require_generation(expected_generation)
                original = self._active
                if expected_sha256 == original.checkpoint_sha256:
                    raise ValueError("the requested checkpoint is already active")
            candidate = BoundCoupledPredictor.load(
                path, binding=self._binding, expected_sha256=expected_sha256, limits=self._limits
            )
            if (candidate.input_width, candidate.output_width) != (
                original.input_width,
                original.output_width,
            ):
                raise ValueError("replacement checkpoint changes the serving input or output width")
            with self._state:
                self._require_generation(expected_generation)
                self._previous = original
                self._active = candidate
                self._generation += 1
                return CheckpointGeneration(self._generation, candidate.checkpoint_sha256)
        finally:
            self._prepare.release()

    def rollback(self, *, expected_generation: int) -> CheckpointGeneration:
        """Restore the previous verified predictor at a new generation without file IO."""
        with self._state:
            self._require_generation(expected_generation)
            previous = self._previous
            if previous is None:
                raise ValueError("there is no retained checkpoint to roll back to")
            self._active = previous
            self._previous = None
            self._generation += 1
            return CheckpointGeneration(self._generation, previous.checkpoint_sha256)
