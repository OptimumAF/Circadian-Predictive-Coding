"""One bounded activity controller for the functional line circuit.

Both modes carry eight tanh values and a caller-owned scalar correction.
Only the feedback mode applies the previous correction to the current drive.
There is no learning, reward input, cross-episode memory or parameter search.
"""

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from src.adapters import line_sensorimotor as line
from src.core.coupled_energy import Array

Mode = Literal["shadow", "feedback"]
TARGET_ACTIVITY = 0.25
CORRECTION_RATE = 1.0 / 16.0
CORRECTION_LIMIT = 0.125


def _fixed_reference() -> line.FixedCircuit:
    sensory, matrices, command = line._wiring()
    ring = matrices["structured"]
    index = np.arange(line.INTEGRATORS)
    # The 0.945 fixed-gain bound depends on the original incoming column sums.
    if (
        ring.shape != (8, 8)
        or np.count_nonzero(ring) != 16
        or not np.all(ring[index, index] == 0.72)
        or not np.all(ring[index, (index + 1) % len(index)] == 0.12)
    ):
        raise ValueError("activity control requires the original structured H8 ring")

    def freeze(matrix: Array) -> Array:
        return np.frombuffer(matrix.tobytes(), dtype=np.float64).reshape(matrix.shape)

    return line.FixedCircuit(freeze(sensory), freeze(ring), freeze(command))


def _vector(values: Array, width: int) -> None:
    if (
        type(values) is not np.ndarray
        or values.dtype != np.float64
        or values.shape != (width,)
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"expected a finite float64 vector of width {width}")


def _unpack(state: Array) -> tuple[Array, float]:
    _vector(state, line.INTEGRATORS + 1)
    hidden = state[:-1]
    correction = float(state[-1])
    if np.any(np.abs(hidden) > 1.0) or abs(correction) > CORRECTION_LIMIT:
        raise ValueError("integration state or activity correction exceeds its bounds")
    return hidden, correction


def _public_input(observation: line.Observation) -> Array:
    if (
        type(observation) is not tuple
        or len(observation) != 3
        or any(type(item) not in (int, float, np.float64) for item in observation)
    ):
        raise ValueError("expected a three-scalar observation")
    try:
        values = np.asarray(observation, dtype=np.float64)
    except OverflowError as error:
        raise ValueError("observation exceeds finite float64") from error
    _vector(values, 3)
    return values


@dataclass(frozen=True)
class ActivityCircuit:
    """Observe or apply bounded negative feedback through the shared Circuit port."""

    mode: Mode
    _fixed: line.FixedCircuit = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.mode) is not str or self.mode not in ("shadow", "feedback"):
            raise ValueError("expected shadow or feedback mode")
        object.__setattr__(self, "_fixed", _fixed_reference())

    def reset(self) -> Array:
        """Clear both activity and adjustment before each new episode."""
        return np.zeros(line.INTEGRATORS + 1, dtype=np.float64)

    def _gain(self, correction: float) -> float:
        return 1.0 + correction if self.mode == "feedback" else 1.0

    def advance(self, observation: line.Observation, state: Array) -> tuple[Array, Array]:
        """Apply the previous gain, then charge this tick's error to the next one."""
        hidden, correction = _unpack(state)
        public = _public_input(observation)
        gain = self._gain(correction)
        if gain == 1.0:
            updated, commands = self._fixed.advance(observation, hidden)
        else:
            drive = np.tanh(public) @ self._fixed.sensory + hidden @ self._fixed.recurrent
            updated = np.tanh(gain * drive)
            commands = np.tanh(updated @ self._fixed.command)

        error = TARGET_ACTIVITY - float(np.mean(np.abs(updated)))
        # Why: clipping the accumulator itself lets opposite evidence release a rail immediately.
        next_correction = np.clip(
            correction + CORRECTION_RATE * error, -CORRECTION_LIMIT, CORRECTION_LIMIT
        )
        return np.append(updated, next_correction), commands

    def activity(self, state: Array) -> dict[str, float | bool]:
        """Report the supplied state's activity and the gain for the next update."""
        hidden, correction = _unpack(state)
        return dict(
            mean_absolute_activity=float(np.mean(np.abs(hidden))),
            correction=correction,
            at_limit=abs(correction) == CORRECTION_LIMIT,
            next_gain=self._gain(correction),
        )

    def receipt(self, weights: Array) -> dict[str, Any]:
        """Describe the fixed rule and its logical payload, including shadow accounting."""
        _vector(weights, line.COMMANDS + 1)
        report = self._fixed.receipt(weights)
        report.update(
            activity_mode=self.mode,
            target_mean_absolute_activity=TARGET_ACTIVITY,
            correction_rate=CORRECTION_RATE,
            correction_limit=CORRECTION_LIMIT,
            gain_range=[1.0 - CORRECTION_LIMIT, 1.0 + CORRECTION_LIMIT]
            if self.mode == "feedback"
            else [1.0, 1.0],
            activity_terms_per_tick=line.INTEGRATORS,
            controller_state_bytes=np.dtype(np.float64).itemsize,
            state_bytes=(line.INTEGRATORS + 1) * np.dtype(np.float64).itemsize,
            learned_controller_parameters=0,
        )
        return report
