"""Fit action-conditioned or action-blind linear dynamics on public line states."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from src.core.coupled_energy import Array

Observation = tuple[float, float]
Transition = tuple[Observation, int, Observation]
MAX_TRANSITIONS = 64


def _features(state: Observation, action: int, conditioned: bool) -> tuple[float, ...]:
    if (
        type(state) is not tuple
        or len(state) != 2
        or any(
            type(value) not in (int, float) or abs(value) > 1.0 + 1e-12 or not isfinite(value)
            for value in state
        )
    ):
        raise ValueError("line state requires two finite public coordinates in [-1, 1]")
    if type(action) is not int or action not in (0, 1):
        raise ValueError("line action requires exact integer 0 or 1")
    base = (1.0, *state)
    return (*base, float(2 * action - 1)) if conditioned else base


@dataclass(frozen=True)
class AffineLineDynamics:
    """A fitted next-observation law without access to environment state."""

    conditioned: bool
    _coefficients: Array

    def predict(self, state: Observation, action: int) -> Observation:
        inputs = np.asarray(_features(state, action, self.conditioned), dtype=np.float64)
        position, goal = inputs @ self._coefficients
        if not np.isfinite((position, goal)).all():
            raise ValueError("line prediction is nonfinite")
        return float(position), float(goal)


def fit_line_dynamics(
    transitions: tuple[Transition, ...], *, conditioned: bool
) -> AffineLineDynamics:
    if type(conditioned) is not bool:
        raise ValueError("conditioned must be an exact boolean")
    if type(transitions) is not tuple or not 1 <= len(transitions) <= MAX_TRANSITIONS:
        raise ValueError("line fit requires a bounded tuple of training transitions")
    design: list[tuple[float, ...]] = []
    targets: list[Observation] = []
    for row in transitions:
        if type(row) is not tuple or len(row) != 3:
            raise ValueError("line fit row requires state, action and next state")
        state, action, next_state = row
        design.append(_features(state, action, conditioned))
        _features(next_state, action, conditioned)
        targets.append(next_state)
    encoded = np.asarray(design, dtype=np.float64)
    try:
        coefficients, _, rank, _ = np.linalg.lstsq(encoded, targets, rcond=1e-12)
    except np.linalg.LinAlgError as error:
        raise ValueError("line fit did not converge") from error
    if rank != encoded.shape[1] or not np.isfinite(coefficients).all():
        raise ValueError("line fit requires a finite full-rank training design")
    owned = np.asarray(coefficients, dtype=np.float64)
    owned.setflags(write=False)
    return AffineLineDynamics(conditioned, owned)
