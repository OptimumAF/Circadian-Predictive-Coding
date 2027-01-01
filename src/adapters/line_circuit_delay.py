"""Fixed extra transmission ticks on the functional circuit's forward ring.

Callers carry the latest H8 vector followed by older rows, newest first. The
circuit owns its fixed weights and keeps no episode cursor or input history.
It neither selects a delay nor fits or evaluates a readout.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.adapters import line_sensorimotor as line
from src.core.coupled_energy import Array

_MAX_EXTRA_TICKS = 2


def _readonly(matrix: Array) -> Array:
    return np.frombuffer(matrix.tobytes(), dtype=np.float64).reshape(matrix.shape)


def _reference() -> line.FixedCircuit:
    sensory, options, command = line._wiring()
    matrix = options["structured"]
    index = np.arange(line.INTEGRATORS)
    # The split below is valid only for these two incoming links per integrator.
    if (
        matrix.shape != (8, 8)
        or np.count_nonzero(matrix) != 16
        or not np.all(matrix[index, index] == 0.72)
        or not np.all(matrix[index, (index + 1) % len(index)] == 0.12)
    ):
        raise ValueError("delay control requires the original structured eight-unit ring")
    return line.FixedCircuit(_readonly(sensory), _readonly(matrix), _readonly(command))


def _check_vector(values: Array, size: int) -> None:
    if (
        type(values) is not np.ndarray
        or values.shape != (size,)
        or values.dtype != np.float64
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"expected a finite float64 vector of length {size}")


def _check_observation(observation: line.Observation) -> None:
    if (
        type(observation) is not tuple
        or len(observation) != 3
        or any(type(value) not in (float, int, np.float64) for value in observation)
    ):
        raise ValueError("expected a three-scalar observation")
    try:
        _check_vector(np.asarray(observation, dtype=np.float64), 3)
    except OverflowError as error:
        raise ValueError("observation exceeds finite float64") from error


@dataclass(frozen=True)
class DelayCircuit:
    """Advance the H8 ring with 0, 1 or 2 additional ticks on next-unit links."""

    extra_ticks: int
    _fixed: line.FixedCircuit = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.extra_ticks) is not int or not 0 <= self.extra_ticks <= _MAX_EXTRA_TICKS:
            raise ValueError("extra transmission ticks must be 0, 1 or 2")
        object.__setattr__(self, "_fixed", _reference())

    @property
    def state_width(self) -> int:
        return line.INTEGRATORS * (1 + self.extra_ticks)

    def reset(self) -> Array:
        """Clear the current state and every prehistory row for a new episode."""
        return np.zeros(self.state_width, dtype=np.float64)

    def advance(self, observation: line.Observation, state: Array) -> tuple[Array, Array]:
        """Use the immediately prior state for self-links and the oldest for forward links."""
        _check_vector(state, self.state_width)
        if np.any(np.abs(state) > 1.0):
            raise ValueError("all current and historical values must be within [-1, 1]")
        _check_observation(observation)
        if self.extra_ticks == 0:
            return self._fixed.advance(observation, state)

        width = line.INTEGRATORS
        matrix = self._fixed.recurrent
        current = state[:width]
        oldest = state[-width:]
        projection = current * matrix.diagonal()
        projection[1:] += oldest[:-1] * matrix.diagonal(offset=1)
        projection[0] += oldest[-1] * matrix[-1, 0]
        sensory = np.tanh(np.asarray(observation, dtype=np.float64)) @ self._fixed.sensory
        integrated = np.tanh(sensory + projection)
        intent = np.tanh(integrated @ self._fixed.command)
        return np.concatenate((integrated, state[:-width])), intent

    def receipt(self, weights: Array) -> dict[str, Any]:
        """Count logical payloads. The age keys include the ordinary one-tick recurrence."""
        _check_vector(weights, line.COMMANDS + 1)
        report = self._fixed.receipt(weights)
        width = line.INTEGRATORS
        current = width * np.dtype(np.float64).itemsize
        history = current * self.extra_ticks
        age = self.extra_ticks + 1
        by_age = {"1": 2 * width} if age == 1 else {"1": width, str(age): width}
        report.update(
            forward_age_ticks=age,
            active_recurrent_edges_by_age=by_age,
            current_state_bytes=current,
            history_bytes=history,
            state_bytes=current + history,
            history_copy_bytes_per_tick=history,
        )
        return report
