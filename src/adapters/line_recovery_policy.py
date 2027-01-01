"""Adapt a frozen eight-state circuit and supplied motor to a fresh policy per episode.

The caller owns the deterministic circuit and provides a fitted readout. Only
observations reach the callback. Scoring, intervention, replay and legal moves
belong to the paired evaluator. There is no task construction, fitting or IO.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np

from src.core.coupled_energy import Array

if TYPE_CHECKING:
    from src.core.line_perturbation_recovery import Observation, Policy


class RecoveryCircuit(Protocol):
    """The externally carried state subset of the fixed circuit interface."""

    def reset(self) -> Array: ...
    def advance(self, observation: Observation, state: Array) -> tuple[Array, Array]: ...


def _vector(value: Array, width: int, name: str) -> Array:
    if (
        type(value) is not np.ndarray
        or value.shape != (width,)
        or value.dtype != np.float64
        or not np.isfinite(value).all()
    ):
        raise ValueError(f"{name} requires a finite float64 vector of length {width}")
    return value


def _check_public(observation: Observation, first: bool) -> None:
    if (
        type(observation) is not tuple
        or len(observation) != 3
        or any(type(value) is not float or not -1.0 <= value <= 1.0 for value in observation)
    ):
        raise ValueError("expected a bounded public observation of three native floats")
    if first:
        if observation not in ((0.0, -1.0, 0.0), (0.0, 1.0, 0.0)):
            raise ValueError("a new episode requires the one-shot center cue")
    elif observation[1] != 0.0:
        raise ValueError("cannot repeat the cue or reuse a policy for another episode")


class RecoveryPolicyFactory:
    """One serial gate's fresh callbacks and counts, including unsuccessful port calls.

    The port must keep all episode memory in the explicit state argument. The
    factory copies even reused port buffers at reset and after each transition.
    Any failed request invalidates the entire comparison, including live siblings.
    """

    def __init__(self, circuit: RecoveryCircuit, weights: Array) -> None:
        self._circuit = circuit
        self._weights = _vector(weights, 5, "readout").copy()
        self._weights.setflags(write=False)
        self._gate: Literal["ready", "reserved", "failed"] = "ready"
        self.reset_attempts = 0
        self.reset_returns = 0
        self.advance_attempts = 0
        self.advance_returns = 0
        self.score_attempts = 0
        self.commands = 0

    def _require_gate(self, expected: Literal["ready", "reserved"]) -> None:
        # A port can catch a nested refusal and return a valid buffer. The
        # enclosing request must see that failure before it can use the buffer.
        if self._gate != expected:
            self._gate = "failed"
            raise ValueError("recovery comparison already failed or is active")

    def _begin(self) -> None:
        self._require_gate("ready")
        # Why this: a port or numerical error can occur after an irreversible
        # call. Reopen only after a fully validated result, never on exception.
        self._gate = "reserved"

    def _finish(self) -> None:
        self._require_gate("reserved")
        self._gate = "ready"

    def __call__(self) -> Policy:
        self._begin()
        if self.reset_attempts >= 16:
            raise ValueError("episode limit exceeded")
        self.reset_attempts += 1
        initial = self._circuit.reset()
        self.reset_returns += 1
        self._require_gate("reserved")
        state = _vector(initial, 8, "reset state").copy()
        if state.any():
            raise ValueError("expected zero initial state")
        ticks = 0
        self._finish()

        def policy(observation: Observation) -> int:
            nonlocal state, ticks
            self._begin()
            # One cue, at most six quiet observations, then five feedback ticks.
            if ticks >= 12 or self.advance_attempts >= 176:
                raise ValueError("recovery observation limit exceeded")
            _check_public(observation, ticks == 0)
            self.advance_attempts += 1
            result = self._circuit.advance(observation, state)
            self.advance_returns += 1
            self._require_gate("reserved")
            if type(result) is not tuple or len(result) != 2:
                raise ValueError("expected a state and command pair")
            successor, commands = result
            state = _vector(successor, 8, "successor state").copy()
            _vector(commands, 4, "commands")
            self.score_attempts += 1
            with np.errstate(over="raise", invalid="raise"):
                score = float(np.append(commands, 1.0) @ self._weights)
            if not np.isfinite(score):
                raise ValueError("nonfinite recovery motor score")
            self._finish()
            ticks += 1
            self.commands += 1
            return int(score > 0.0)

        return policy
