"""Literal numerical controls for activity feedback. No tasks or head fitting."""

from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pytest

from src.adapters import line_sensorimotor as line
from src.adapters.line_circuit_homeostasis import ActivityCircuit

ZERO = (0.0, 0.0, 0.0)
DRIVE = (0.25, -0.375, 0.75)


def test_shadow_tracks_activity_but_never_changes_the_original_transition():
    sensory, matrices, command = line._wiring()
    original = line.FixedCircuit(sensory, matrices["structured"], command)
    shadow: line.Circuit = ActivityCircuit("shadow")
    estimated = shadow.reset()
    estimated[:8] = np.linspace(-0.8, 0.4, 8)
    estimated[-1] = 0.125
    reference = estimated[:8].copy()
    for public in (DRIVE, ZERO, (-0.8, 0.1, -0.25), ZERO):
        reference, output = original.advance(public, reference)
        before = estimated.copy()
        estimated, commands = shadow.advance(public, estimated)
        np.testing.assert_array_equal(estimated[:8], reference)
        np.testing.assert_array_equal(commands, output)
        assert estimated[-1] == pytest.approx(
            np.clip(before[-1] + (0.25 - sum(abs(reference)) / 8) / 16, -0.125, 0.125),
            rel=1e-12,
            abs=1e-12,
        )


def test_correction_affects_only_the_following_tick_and_never_reaches_the_readout_directly():
    shadow, feedback = ActivityCircuit("shadow"), ActivityCircuit("feedback")
    shadow_state, shadow_command = shadow.advance(ZERO, shadow.reset())
    state, command = feedback.advance(ZERO, feedback.reset())
    np.testing.assert_array_equal(shadow_state, state)
    np.testing.assert_array_equal(shadow_command, command)
    assert state[-1] == 0.25 / 16
    assert feedback.activity(state)["next_gain"] == 1 + 0.25 / 16
    assert shadow.activity(shadow_state)["next_gain"] == 1
    active, _ = feedback.advance(DRIVE, state)
    fixed, _ = shadow.advance(DRIVE, shadow_state)
    assert np.all(np.abs(active[:8]) > np.abs(fixed[:8]))


@pytest.mark.parametrize("previous", (-0.125, 0.0, 0.125))
def test_component_equations_and_old_correction_match_a_scalar_oracle(previous):
    circuit = ActivityCircuit("feedback")
    initial = np.append(np.linspace(-0.8, 0.5, 8), previous)
    snapshot = initial.copy()
    x, y, z = np.tanh(DRIVE)
    sensory = [0.6 * x, -0.6 * x, y, -y, 0.8 * y, -0.8 * y, 0.5 * z, -0.5 * z]
    expected = np.array(
        [
            np.tanh((1 + previous) * (sensory[i] + 0.72 * initial[i] + 0.12 * initial[(i - 1) % 8]))
            for i in range(8)
        ]
    )
    motor = np.tanh(expected[:4] + 0.35 * expected[4:])
    adjusted = min(0.125, max(-0.125, previous + (0.25 - sum(abs(expected)) / 8) / 16))
    state, command = circuit.advance(DRIVE, initial)
    np.testing.assert_allclose(state, np.append(expected, adjusted), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(command, motor, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(initial, snapshot)
    assert not np.shares_memory(state, initial)
    assert not np.shares_memory(state, command)
    if previous == 0.0:
        sensory_matrix, matrices, commands = line._wiring()
        fixed = line.FixedCircuit(sensory_matrix, matrices["structured"], commands)
        base_hidden, base_command = fixed.advance(DRIVE, initial[:8])
        np.testing.assert_array_equal(state[:8], base_hidden)
        np.testing.assert_array_equal(command, base_command)


def test_correction_uses_absolute_activity_and_not_the_sign_of_the_signal():
    circuit = ActivityCircuit("feedback")
    positive = circuit.reset()
    positive[:8] = np.linspace(-1.0, 0.6, 8)
    positive[-1] = 0.03125
    negative = positive.copy()
    negative[:8] *= -1
    left, a = circuit.advance((0.75, -0.5, 1.0), positive)
    right, b = circuit.advance((-0.75, 0.5, -1.0), negative)
    np.testing.assert_allclose(left[:8], -right[:8], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a, -b, rtol=1e-12, atol=1e-12)
    assert left[-1] == pytest.approx(right[-1], abs=1e-12, rel=1e-12)
    assert left[-1] < positive[-1]


def test_activity_on_target_leaves_adjustment_unchanged():
    controller = ActivityCircuit("feedback")
    initial = controller.reset()
    initial[:8] = np.arctanh(0.25) / 0.84
    state, _ = controller.advance(ZERO, initial)
    assert controller.activity(state)["mean_absolute_activity"] == pytest.approx(
        0.25, rel=1e-12, abs=1e-12
    )
    assert abs(state[-1]) <= 1e-12


@pytest.mark.parametrize("mode", ("shadow", "feedback"))
def test_both_rails_discard_excess_and_release_on_reversed_error(mode):
    controller = ActivityCircuit(mode)
    upper = controller.reset()
    for _ in range(10):
        upper, _ = controller.advance(ZERO, upper)
    assert upper[-1] == 0.125 and controller.activity(upper)["at_limit"]
    assert not upper[:-1].any()
    released, _ = controller.advance((2.0, 2.0, 2.0), upper)
    assert -0.125 < released[-1] < 0.125
    assert not controller.activity(released)["at_limit"]

    lower = controller.reset()
    lower[-1] = -0.124
    for _ in range(3):
        lower, _ = controller.advance((2.0, 2.0, 2.0), lower)
        assert lower[-1] == -0.125 and controller.activity(lower)["at_limit"]
    # A literal low-activity state isolates one controller update at the lower bound.
    quiet = controller.reset()
    quiet[-1] = lower[-1]
    released, _ = controller.advance(ZERO, quiet)
    assert released[-1] == -0.125 + 0.25 / 16


def test_fixed_drive_responds_monotonically_to_the_prior_adjustment():
    controller = ActivityCircuit("feedback")
    observations = []
    for adjustment in (-0.125, 0.0, 0.125):
        state = controller.reset()
        state[-1] = adjustment
        after, _ = controller.advance(DRIVE, state)
        observations.append(controller.activity(after)["mean_absolute_activity"])
    assert observations[0] < observations[1] < observations[2]


@pytest.mark.parametrize("mode", ("shadow", "feedback"))
def test_extreme_finite_observations_preserve_state_and_command_bounds(mode):
    circuit = ActivityCircuit(mode)
    largest = float(np.finfo(np.float64).max)
    state = circuit.reset()
    state[:8] = 1.0
    state[-1] = 0.125
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for _ in range(8):
            state, command = circuit.advance((largest, -largest, largest), state)
            assert np.isfinite(state).all() and np.isfinite(command).all()
            assert np.max(np.abs(state[:-1])) <= 1.0
            assert np.max(np.abs(command)) <= 1.0
            assert -0.125 <= state[-1] <= 0.125


def test_same_input_and_gain_preserve_the_single_tick_integration_bound():
    circuit = ActivityCircuit("feedback")
    left = circuit.reset()
    right = circuit.reset()
    left[2] = 1e-4
    right[2] = -1e-4
    left[-1] = right[-1] = 0.125
    a, _ = circuit.advance(ZERO, left)
    b, _ = circuit.advance(ZERO, right)
    assert np.max(np.abs(a[:-1] - b[:-1])) <= 0.945 * 2e-4 + 1e-12


def test_state_and_receipts_are_independent_even_after_a_second_call():
    circuit = ActivityCircuit("feedback")
    prior = circuit.reset()
    first, a = circuit.advance(DRIVE, prior)
    branch, _ = circuit.advance(ZERO, prior)
    branch.fill(1.0)
    second, b = circuit.advance(DRIVE, prior)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(circuit.reset(), np.zeros(9))
    assert not prior.any()
    weights = np.zeros(5)
    active = circuit.receipt(weights)
    shadow = ActivityCircuit("shadow").receipt(weights)
    assert active["gain_range"] == [0.875, 1.125]
    assert shadow["gain_range"] == [1.0, 1.0]
    assert active["stored_dense_array_bytes"] == shadow["stored_dense_array_bytes"] == 1000
    assert active["state_bytes"] == shadow["state_bytes"] == 72
    assert active["controller_state_bytes"] == 8
    assert active["activity_terms_per_tick"] == 8
    assert active["learned_controller_parameters"] == 0
    active["gain_range"][0] = 0
    assert circuit.receipt(weights)["gain_range"] == [0.875, 1.125]
    with pytest.raises(FrozenInstanceError):
        setattr(circuit, "mode", "shadow")
    with pytest.raises(ValueError):
        circuit._fixed.recurrent.setflags(write=True)


@pytest.mark.parametrize("mode", (True, "closed", 0, "FEEDBACK", None))
def test_unknown_controller_modes_are_rejected(mode: Any):
    with pytest.raises(ValueError, match="mode"):
        ActivityCircuit(mode)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(8),
        np.zeros(9, dtype=np.float32),
        np.zeros((9, 1)),
        np.full(9, np.nan),
        np.append(np.zeros(8), 0.12500001),
        np.append(np.full(8, -1.01), 0.0),
        np.append(np.zeros(8), np.inf),
    ],
)
def test_invalid_recurrent_or_controller_state_is_refused_atomically(bad):
    before = bad.tobytes()
    circuit = ActivityCircuit("feedback")
    with pytest.raises(ValueError):
        circuit.advance(ZERO, bad)
    with pytest.raises(ValueError):
        circuit.activity(bad)
    assert bad.tobytes() == before


def test_invalid_observations_and_readout_are_refused_without_reusing_feedback():
    circuit = ActivityCircuit("feedback")
    prior = circuit.reset()
    malformed: tuple[Any, ...] = (
        (0.0,),
        ("0", 0, 0),
        (0, np.nan, 0),
        (np.inf, 0, 0),
        (10**400, 0, 0),
    )
    for observation in malformed:
        with pytest.raises(ValueError):
            circuit.advance(observation, prior)
    assert not prior.any()
    for weights in (np.ones(4), np.full(5, np.nan)):
        with pytest.raises(ValueError):
            circuit.receipt(weights)
