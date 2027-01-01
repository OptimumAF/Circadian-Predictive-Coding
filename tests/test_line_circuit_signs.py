"""Synthetic controls for recurrent sign placement. No episodes or training."""

from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pytest

from src.adapters import line_sensorimotor as line
from src.adapters.line_circuit_signs import SignCircuit


def test_source_and_destination_arms_change_exactly_the_eight_forward_signs():
    baseline = line._wiring()[1]["structured"]
    indexes = np.arange(8)
    next_unit = (indexes + 1) % 8
    signs = np.array([1, -1, 1, -1, 1, -1, 1, -1])
    source, destination = SignCircuit("source"), SignCircuit("destination")
    a, b = source._circuit.recurrent, destination._circuit.recurrent
    assert np.array_equal(a != b, np.roll(np.eye(8, dtype=bool), 1, axis=1))
    for arm, matrix in ((source, a), (destination, b)):
        assert np.array_equal(np.abs(matrix), baseline)
        assert np.array_equal(np.diag(matrix), 0.72 * signs)
        for axis in (0, 1):
            np.testing.assert_allclose(np.sum(abs(matrix), axis=axis), 0.84, atol=1e-12, rtol=1e-12)
        assert np.count_nonzero(matrix == -0.72) == np.count_nonzero(matrix == -0.12) == 4
        assert arm.receipt(np.zeros(5))["recurrent_negative_edges"] == 8
    assert np.array_equal(a[indexes, next_unit], 0.12 * signs)
    assert np.array_equal(b[indexes, next_unit], -0.12 * signs)


def test_positive_arm_exactly_reproduces_the_structured_port():
    sensory, matrices, command = line._wiring()
    baseline = line.FixedCircuit(sensory, matrices["structured"], command)
    control: line.Circuit = SignCircuit("positive")
    state = np.linspace(-1.0, 1.0, 8)
    for observation in ((0.25, 0.0, -0.5), (0.0, -0.25, 0.5)):
        original = baseline.advance(observation, state)
        observed = control.advance(observation, state)
        for reference, actual in zip(original, observed, strict=True):
            np.testing.assert_array_equal(reference, actual)
        state = observed[0]


@pytest.mark.parametrize("arm", ("positive", "source", "destination"))
def test_synthetic_tick_matches_component_equations_and_preserves_state(arm):
    circuit = SignCircuit(arm)
    observation = (0.3, -0.75, 0.1)
    prior = np.linspace(-0.75, 0.25, 8)
    original = prior.copy()
    current, commands = circuit.advance(observation, prior)
    position, cue, motion = np.tanh(observation)
    sensory = np.array(
        [
            0.6 * position,
            -0.6 * position,
            cue,
            -cue,
            0.8 * cue,
            -0.8 * cue,
            0.5 * motion,
            -0.5 * motion,
        ]
    )
    signs = np.ones(8) if arm == "positive" else np.array([1, -1] * 4)
    relay = np.roll(signs, 1) if arm == "source" else signs
    expected = np.tanh(sensory + 0.72 * prior * signs + 0.12 * np.roll(prior, 1) * relay)
    np.testing.assert_allclose(current, expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        commands, np.tanh(expected[:4] + 0.35 * expected[4:]), atol=1e-12, rtol=1e-12
    )
    assert not np.shares_memory(current, prior)
    np.testing.assert_array_equal(prior, original)


@pytest.mark.parametrize("arm", ("positive", "source", "destination"))
def test_extreme_observations_preserve_bounds_and_contract_under_shared_drive(arm):
    circuit = SignCircuit(arm)
    top = float(np.finfo(np.float64).max)
    left, right = np.ones(8), -np.ones(8)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for tick in range(16):
            difference = np.max(np.abs(left - right))
            drive = (top, -top, 0.0) if tick % 2 == 0 else (-top, top, -top)
            left, intent_left = circuit.advance(drive, left)
            right, intent_right = circuit.advance(drive, right)
            assert np.max(np.abs(left - right)) <= 0.84 * difference + 1e-12
            for output in (left, right, intent_left, intent_right):
                assert np.isfinite(output).all()
                assert np.max(np.abs(output)) <= 1


@pytest.mark.parametrize("arm", ("positive", "source", "destination"))
def test_wiring_and_receipts_survive_attempted_mutation_and_reset(arm):
    circuit = SignCircuit(arm)
    fixed = circuit._circuit
    for array in (fixed.sensory, fixed.recurrent, fixed.command):
        with pytest.raises(ValueError):
            array[0, 0] = 1
        with pytest.raises(ValueError):
            array.setflags(write=True)
    with pytest.raises(FrozenInstanceError):
        setattr(circuit, "placement", "other")
    circuit.reset().fill(1.0)
    assert not circuit.reset().any()
    weights = np.zeros(5)
    original = circuit.receipt(weights)
    held = circuit.receipt(weights)
    held["recurrent_source_destination_weights"][0][0] = 12
    held["recurrent_row_l1"][0] = 8
    assert circuit.receipt(weights) == original
    assert original["sign_placement"] == arm
    assert original["recurrent_edges"] == 16
    assert original["stored_dense_array_bytes"] == (24 + 64 + 32 + 5) * 8
    assert original["recurrent_negative_edges"] == (0 if arm == "positive" else 8)


@pytest.mark.parametrize("placement", ("", "inhibitory", None, True, 1))
def test_reject_unknown_placements(placement):
    with pytest.raises(ValueError, match="placement"):
        SignCircuit(placement)


@pytest.mark.parametrize(
    "invalid",
    [np.zeros((1, 8)), np.zeros(8, dtype=np.float32), np.full(8, -1.01), np.full(8, np.nan)],
)
def test_reject_invalid_or_unbounded_state(invalid):
    with pytest.raises(ValueError):
        SignCircuit("source").advance((0.0, 0.0, 0.0), invalid)


@pytest.mark.parametrize(
    "observation",
    [(0.0, np.nan, 0.0), (np.inf, 0.0, 0.0), (0.0,), ("1", 0.0, 0.0), (10**400, 0, 0)],
)
def test_reject_invalid_observations_without_changing_prior(observation: Any):
    prior = np.zeros(8)
    with pytest.raises(ValueError):
        SignCircuit("destination").advance(observation, prior)
    assert not prior.any()


@pytest.mark.parametrize("invalid", [np.ones(4), np.full(5, np.nan)])
def test_reject_invalid_receipt_weights(invalid):
    with pytest.raises(ValueError):
        SignCircuit("source").receipt(invalid)
