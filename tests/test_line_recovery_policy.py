"""Direct callback controls using invented buffers and triples only."""

import numpy as np
import pytest

from src.adapters.line_recovery_policy import RecoveryPolicyFactory

CUE = (0.0, 1.0, 0.0)
QUIET = (0.0, 0.0, 0.0)
FEEDBACK = (-0.5, 0.0, -0.5)


class LiteralPort:
    """Reuse the same scratch array for reset and every successor."""

    def __init__(self):
        self.buffer = np.zeros(8)
        self.commands = np.zeros(4)
        self.inputs = []
        self.states = []

    def reset(self):
        return self.buffer

    def advance(self, observation, state):
        self.inputs.append(observation)
        self.states.append(tuple(state))
        self.buffer[:] = state
        self.buffer[0] += observation[1]
        self.buffer[1] += 0.125
        return self.buffer, self.commands


def test_interleaved_callbacks_own_state_and_forward_measured_displacement():
    port = LiteralPort()
    weights = np.array([2.0, -1.0, 0.5, 3.0, -0.5])
    factory = RecoveryPolicyFactory(port, weights)
    weights[:] = 0.0
    first = factory()
    port.buffer[:] = 0.25
    port.commands[:] = (0.5, 0.5, 0.0, 0.0)
    tied = first(CUE)
    assert type(tied) is int and tied == 0
    port.buffer[:] = 0.0
    second = factory()
    assert first is not second
    port.commands[:] = (0.0, 0.0, 0.0, 0.25)
    assert second((0.0, -1.0, 0.0)) == 1
    assert first(QUIET) == 1
    port.commands[:] = (0.0, 0.0, 0.5, 0.0)
    assert second(FEEDBACK) == 0
    assert port.inputs == [CUE, (0.0, -1.0, 0.0), QUIET, FEEDBACK]
    assert port.states[0] == port.states[1] == (0.0,) * 8
    assert port.states[2][:2] == (1.0, 0.125)
    assert port.states[3][:2] == (-1.0, 0.125)
    assert factory.reset_attempts == factory.reset_returns == 2
    assert factory.advance_attempts == factory.advance_returns == 4
    assert factory.score_attempts == factory.commands == 4


@pytest.mark.parametrize(
    "readout", [np.zeros(4), np.zeros((5, 1)), np.zeros(5, dtype=np.float32), np.full(5, np.nan)]
)
def test_bad_motor_is_rejected_before_reset(readout):
    with pytest.raises(ValueError, match="readout"):
        RecoveryPolicyFactory(LiteralPort(), readout)


def test_nonzero_reset_is_rejected_before_observations():
    port = LiteralPort()
    port.buffer[0] = 0.25
    factory = RecoveryPolicyFactory(port, np.zeros(5))
    with pytest.raises(ValueError, match="zero initial"):
        factory()
    assert factory.reset_attempts == factory.reset_returns == 1
    assert factory.advance_attempts == 0


@pytest.mark.parametrize(
    "bad", [QUIET, (0.0, True, 0.0), (0.0, 1.0, float("nan")), (0.0, 1.0, 0.0, 1.0)]
)
def test_bad_public_inputs_invalidate_the_whole_comparison(bad):
    factory = RecoveryPolicyFactory(LiteralPort(), np.zeros(5))
    first, second = factory(), factory()
    with pytest.raises(ValueError):
        first(bad)
    with pytest.raises(ValueError, match="failed"):
        second(CUE)
    with pytest.raises(ValueError, match="failed"):
        factory()
    assert factory.reset_attempts == 2
    assert factory.advance_attempts == 0


def test_new_cue_requires_a_new_episode_callback():
    factory = RecoveryPolicyFactory(LiteralPort(), np.zeros(5))
    policy = factory()
    policy(CUE)
    with pytest.raises(ValueError, match="repeat"):
        policy(CUE)
    assert factory.advance_attempts == 1


@pytest.mark.parametrize("fault", ["state", "commands", "shape"])
def test_failed_port_returns_are_charged_without_an_action(fault):
    class FaultyPort(LiteralPort):
        def advance(self, observation, state):
            successor, commands = super().advance(observation, state)
            if fault == "state":
                return successor[:-1], commands
            if fault == "commands":
                commands[0] = np.inf
            else:
                return successor, np.zeros(5)
            return successor, commands

    port = FaultyPort()
    factory = RecoveryPolicyFactory(port, np.zeros(5))
    policy = factory()
    with pytest.raises(ValueError):
        policy(CUE)
    assert factory.advance_attempts == factory.advance_returns == 1
    assert factory.score_attempts == factory.commands == 0


def test_broken_port_call_disables_retry_and_keeps_the_charge():
    class BrokenPort(LiteralPort):
        def advance(self, observation, state):
            raise RuntimeError("interrupted")

    factory = RecoveryPolicyFactory(BrokenPort(), np.zeros(5))
    policy = factory()
    with pytest.raises(RuntimeError, match="interrupted"):
        policy(CUE)
    with pytest.raises(ValueError, match="failed"):
        policy(CUE)
    assert factory.advance_attempts == 1 and factory.advance_returns == 0
    assert factory.commands == 0


def test_valid_vectors_cannot_emit_an_infinite_score():
    port = LiteralPort()
    port.commands[:] = 1.0
    factory = RecoveryPolicyFactory(port, np.full(5, np.finfo(np.float64).max))
    with pytest.raises((ValueError, FloatingPointError)):
        factory()(CUE)
    assert factory.advance_returns == factory.score_attempts == 1
    assert factory.commands == 0


def test_thirteenth_observation_is_refused_before_dispatch():
    factory = RecoveryPolicyFactory(LiteralPort(), np.zeros(5))
    policy = factory()
    policy(CUE)
    for _ in range(11):
        policy(QUIET)
    with pytest.raises(ValueError, match="observation limit"):
        policy(QUIET)
    assert factory.advance_attempts == factory.commands == 12


def test_seventeenth_episode_is_refused_before_reset():
    factory = RecoveryPolicyFactory(LiteralPort(), np.zeros(5))
    for _ in range(16):
        factory()
    with pytest.raises(ValueError, match="episode limit"):
        factory()
    assert factory.reset_attempts == factory.reset_returns == 16
    assert factory.advance_attempts == 0
