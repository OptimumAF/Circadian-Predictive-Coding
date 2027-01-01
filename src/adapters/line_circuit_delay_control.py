"""Control the source age of the H8 ring with two equally sized registers.

Both arms pay for history, tap packing and the original split transition.
The pair reader accepts a bounded synthetic input and returns all detached
states and commands. No task, labels, model fitting or result selection.
"""

from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np

from src.adapters import line_sensorimotor as line
from src.adapters.line_circuit_delay import DelayCircuit, _check_observation, _check_vector
from src.core.coupled_energy import Array

MAX_TICKS = 8


@dataclass(frozen=True)
class MatchedDelayCircuit:
    """Choose the current (age 1) or previous (age 2) row for the forward links."""

    forward_age_ticks: int
    _kernel: DelayCircuit = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.forward_age_ticks) is not int or self.forward_age_ticks not in (1, 2):
            raise ValueError("matched forward age must be one or two exact ticks")
        object.__setattr__(self, "_kernel", DelayCircuit(1))

    def reset(self) -> Array:
        return self._kernel.reset()

    def advance(self, observation: line.Observation, state: Array) -> tuple[Array, Array]:
        """Shift both rows identically, even when the older row is only a shadow."""
        # Validate the actual register first. Otherwise packing the newest row
        # twice could hide corrupt prehistory in just the immediate arm.
        _check_vector(state, self._kernel.state_width)
        if np.any(np.abs(state) > 1.0):
            raise ValueError("both rows must be within [-1, 1]")
        current, previous = state.reshape(2, line.INTEGRATORS)
        forward = current if self.forward_age_ticks == 1 else previous
        return self._kernel.advance(observation, np.concatenate((current, forward)))

    def receipt(self, weights: Array) -> dict[str, Any]:
        """Return the logical payloads, including the common temporary input."""
        report = self._kernel.receipt(weights)
        if self.forward_age_ticks == 1:
            report.update(
                forward_age_ticks=1,
                active_recurrent_edges_by_age={"1": 2 * line.INTEGRATORS},
            )
        report["tap_pack_bytes_per_tick"] = report["state_bytes"]
        return report


class TapOutput(NamedTuple):
    register: tuple[float, ...]
    commands: tuple[float, ...]


class PairedTick(NamedTuple):
    shadow: TapOutput
    lagged: TapOutput


def compare_delay_taps(observations: tuple[line.Observation, ...]) -> tuple[PairedTick, ...]:
    """Start both arms at zero and expose the complete ordered synthetic comparison."""
    if type(observations) is not tuple or not 1 <= len(observations) <= MAX_TICKS:
        raise ValueError("expected a tuple of one through eight observations")
    for observation in observations:
        _check_observation(observation)

    def trace(age: int) -> list[TapOutput]:
        arm = MatchedDelayCircuit(age)
        state = arm.reset()
        outputs = []
        for observation in observations:
            state, commands = arm.advance(observation, state)
            outputs.append(TapOutput(tuple(map(float, state)), tuple(map(float, commands))))
        return outputs

    return tuple(PairedTick(a, b) for a, b in zip(trace(1), trace(2), strict=True))
