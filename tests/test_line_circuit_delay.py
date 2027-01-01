"""Software-only register and algebra controls using literal pulses and vectors."""

from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pytest

from src.adapters import line_sensorimotor as line
from src.adapters.line_circuit_delay import DelayCircuit

ZERO = (0.0, 0.0, 0.0)


def test_zero_extra_ticks_reproduce_the_original_state_and_commands_exactly():
    sensory, matrices, command = line._wiring()
    original = line.FixedCircuit(sensory, matrices["structured"], command)
    control: line.Circuit = DelayCircuit(0)
    state = np.linspace(-1.0, 1.0, 8)
    public = (0.125, -0.75, 0.25)
    np.testing.assert_array_equal(control.reset(), original.reset())
    for _ in range(4):
        expected, expected_commands = original.advance(public, state)
        state, actual = control.advance(public, state)
        np.testing.assert_array_equal(state, expected)
        np.testing.assert_array_equal(actual, expected_commands)


@pytest.mark.parametrize("extra", (0, 1, 2))
@pytest.mark.parametrize("source", (0, 7))
def test_the_forward_impulse_arrives_after_the_declared_extra_ticks(extra, source):
    circuit = DelayCircuit(extra)
    state = circuit.reset()
    state[source] = 1.0  # h[0] at the source, with every earlier state zero.
    successor = (source + 1) % 8
    for tick in range(1, extra + 2):
        state, _ = circuit.advance(ZERO, state)
        if tick == 1:
            assert state[source] == pytest.approx(np.tanh(0.72), abs=1e-12, rel=1e-12)
        if tick <= extra:
            assert state[successor] == 0.0
        else:
            assert state[successor] == pytest.approx(np.tanh(0.12), abs=1e-12, rel=1e-12)


@pytest.mark.parametrize("extra", (0, 1, 2))
def test_each_link_uses_its_declared_row_and_only_the_latest_state_drives_commands(extra):
    circuit = DelayCircuit(extra)
    state = np.linspace(-1.0, 0.9, 8 * (1 + extra))
    before = state.copy()
    position, cue, displacement = np.tanh([0.5, -0.25, 0.125])
    drive = np.array(
        [
            0.6 * position,
            -0.6 * position,
            cue,
            -cue,
            0.8 * cue,
            -0.8 * cue,
            0.5 * displacement,
            -0.5 * displacement,
        ]
    )
    expected = np.array(
        [
            np.tanh(drive[j] + 0.72 * state[j] + 0.12 * state[extra * 8 + (j - 1) % 8])
            for j in range(8)
        ]
    )
    result, intent = circuit.advance((0.5, -0.25, 0.125), state)
    np.testing.assert_allclose(result[:8], expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        intent, np.tanh(expected[:4] + 0.35 * expected[4:]), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_array_equal(result[8:], before[:-8])
    np.testing.assert_array_equal(state, before)
    assert not np.shares_memory(result, state) and not np.shares_memory(result, intent)


def test_reset_branch_and_interleaving_have_no_circuit_owned_history():
    circuit = DelayCircuit(2)
    old = circuit.reset()
    state, _ = circuit.advance((0.6, 0.3, -0.4), old)
    assert not old.any() and not state[8:].any()
    expected, _ = circuit.advance(ZERO, state)
    alternate, _ = circuit.advance((0.1, 0.2, 0.3), state)
    alternate.fill(1.0)
    fresh, intent = circuit.advance(ZERO, circuit.reset())
    assert not fresh.any() and not intent.any()
    actual, _ = circuit.advance(ZERO, state)
    np.testing.assert_array_equal(actual, expected)
    assert not np.shares_memory(fresh, actual)


@pytest.mark.parametrize("extra", (0, 1, 2))
def test_extreme_finite_drive_contracts_over_one_complete_history_window(extra):
    circuit = DelayCircuit(extra)
    left = np.full_like(circuit.reset(), 1.0)
    right = -left
    largest = float(np.finfo(np.float64).max)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for _ in range(3):
            initial_gap = float(np.max(np.abs(left - right)))
            for _ in range(extra + 1):
                gap = float(np.max(np.abs(left - right)))
                left, a = circuit.advance((largest, 0.0, -largest), left)
                right, b = circuit.advance((largest, 0.0, -largest), right)
                for result in (left, right, a, b):
                    assert np.isfinite(result).all() and np.max(np.abs(result)) <= 1
                assert np.max(np.abs(left - right)) <= gap + 1e-12
            assert np.max(np.abs(left - right)) <= 0.84 * initial_gap + 1e-12


@pytest.mark.parametrize("extra", (0, 1, 2))
def test_cost_receipt_preserves_edges_and_accounts_for_transport_and_storage(extra):
    circuit = DelayCircuit(extra)
    original = line._wiring()[1]["structured"]
    np.testing.assert_array_equal(circuit._fixed.recurrent, original)
    with pytest.raises(ValueError):
        circuit._fixed.recurrent.setflags(write=True)
    with pytest.raises(FrozenInstanceError):
        setattr(circuit, "extra_ticks", 0)
    weights = np.zeros(5)
    first = circuit.receipt(weights)
    assert first["recurrent_edges"] == 16
    assert first["active_recurrent_edges_by_age"] == (
        {"1": 16} if extra == 0 else {"1": 8, str(extra + 1): 8}
    )
    assert first["stored_dense_array_bytes"] == (24 + 64 + 32 + 5) * 8
    assert first["current_state_bytes"] == 64
    assert first["history_bytes"] == first["history_copy_bytes_per_tick"] == 64 * extra
    assert first["state_bytes"] == circuit.reset().nbytes == 64 * (1 + extra)
    assert first["forward_age_ticks"] == 1 + extra
    first["active_recurrent_edges_by_age"].clear()
    assert sum(circuit.receipt(weights)["active_recurrent_edges_by_age"].values()) == 16


@pytest.mark.parametrize("delay", (-1, 3, True, 1.0, None))
def test_reject_invalid_delay_before_creating_wiring(delay: Any):
    with pytest.raises(ValueError, match="extra"):
        DelayCircuit(delay)


@pytest.mark.parametrize(
    "state",
    [np.zeros(8), np.zeros((3, 8)), np.zeros(24, dtype=np.float32), np.zeros(25), np.ones(24)],
)
def test_reject_malformed_or_contaminated_histories(state):
    port = DelayCircuit(2)
    if state.shape == (24,) and state.dtype == np.float64:
        for value in (np.nan, np.inf, 1.01, -1.01):
            for index in (0, 10, 23):
                damaged = state.copy()
                damaged[index] = value
                prior = damaged.tobytes()
                with pytest.raises(ValueError):
                    port.advance(ZERO, damaged)
                assert damaged.tobytes() == prior
    else:
        with pytest.raises(ValueError):
            port.advance(ZERO, state)


def test_reject_malformed_observations_and_readout_receipts_without_partial_state():
    circuit = DelayCircuit(1)
    state = circuit.reset()
    bad: tuple[Any, ...] = (
        (0.0,),
        (0.0, np.inf, 0.0),
        ("0", 0.0, 0.0),
        (0.0, 0.0, np.nan),
        (10**400, 0, 0),
    )
    for observation in bad:
        with pytest.raises(ValueError):
            circuit.advance(observation, state)
    assert not state.any()
    for weights in (np.zeros(4), np.full(5, np.nan)):
        with pytest.raises(ValueError):
            circuit.receipt(weights)
