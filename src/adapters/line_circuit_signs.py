"""Fixed recurrent sign controls for the functional eight-integrator circuit.

All three choices use the existing sensory and command paths. These numerical
signs specify the effect of a source state on its next targets. They encode no
recorded cell types. This module never fits, scores or selects a circuit.
"""

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from src.adapters import line_sensorimotor as line
from src.core.coupled_energy import Array

Placement = Literal["positive", "source", "destination"]
POLARITY = (1, -1, 1, -1, 1, -1, 1, -1)


def _fixed_wiring(placement: Placement) -> line.FixedCircuit:
    if type(placement) is not str or placement not in ("positive", "source", "destination"):
        raise ValueError("expected positive, source or destination sign placement")
    sensory, matrices, command = line._wiring()
    matrix = matrices["structured"].copy()
    index = np.arange(len(POLARITY))
    neighbor = (index + 1) % len(index)
    # Why: a different scaffold could destroy the matching or the contraction bound.
    if (
        matrix.shape != (8, 8)
        or np.count_nonzero(matrix) != 16
        or not np.all(matrix[index, index] == 0.72)
        or not np.all(matrix[index, neighbor] == 0.12)
    ):
        raise ValueError("expected the original eight-unit structured ring")
    if placement != "positive":
        signs = np.asarray(POLARITY)
        matrix[index, index] *= signs
        matrix[index, neighbor] *= signs if placement == "source" else signs[neighbor]
    return line.FixedCircuit(_freeze(sensory), _freeze(matrix), _freeze(command))


def _freeze(matrix: Array) -> Array:
    # An immutable backing buffer prevents a caller from restoring the write flag.
    return np.frombuffer(matrix.tobytes(), dtype=np.float64).reshape(matrix.shape)


def _require_vector(values: Array, width: int) -> None:
    if (
        type(values) is not np.ndarray
        or values.shape != (width,)
        or values.dtype != np.float64
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"expected a finite float64 vector of width {width}")


@dataclass(frozen=True)
class SignCircuit:
    """A fixed recurrent sign assignment behind the shared Circuit interface."""

    placement: Placement
    _circuit: line.FixedCircuit = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_circuit", _fixed_wiring(self.placement))

    def reset(self) -> Array:
        return self._circuit.reset()

    def advance(self, observation: line.Observation, state: Array) -> tuple[Array, Array]:
        _require_vector(state, line.INTEGRATORS)
        if np.any(np.abs(state) > 1.0):
            raise ValueError("expected a recurrent state within [-1, 1]")
        if (
            type(observation) is not tuple
            or len(observation) != 3
            or any(type(item) not in (float, int, np.float64) for item in observation)
        ):
            raise ValueError("expected a three-scalar observation")
        try:
            public = np.asarray(observation, dtype=np.float64)
        except OverflowError as error:
            raise ValueError("observation exceeds finite float64") from error
        _require_vector(public, 3)
        return self._circuit.advance(observation, state)

    def receipt(self, weights: Array) -> dict[str, Any]:
        """Return detached signed wiring alongside the existing readout cost fields."""
        _require_vector(weights, line.COMMANDS + 1)
        receipt = self._circuit.receipt(weights)
        matrix = self._circuit.recurrent
        receipt.update(
            sign_placement=self.placement,
            recurrent_source_destination_weights=matrix.tolist(),
            recurrent_negative_edges=int(np.count_nonzero(matrix < 0)),
        )
        return receipt
