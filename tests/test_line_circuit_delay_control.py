"""Deterministic, literal one-factor transition controls without a simulator."""

from typing import Any

import numpy as np
import pytest

from src.adapters import line_sensorimotor as line
from src.adapters.line_circuit_delay import DelayCircuit
from src.adapters.line_circuit_delay_control import MatchedDelayCircuit, compare_delay_taps

ZERO = (0.0, 0.0, 0.0)
DRIVE = (0.25, -0.5, 0.75)
TOL = 1e-12


def test_pair_keeps_every_tick_and_matches_both_original_transition_references():
    observations = (ZERO, DRIVE, ZERO, (-0.75, 0.25, 0.0), ZERO, ZERO, DRIVE, ZERO)
    paired = compare_delay_taps(observations)
    assert len(paired) == len(observations)
    assert paired[0].shadow == paired[0].lagged
    assert paired[1].shadow == paired[1].lagged
    assert paired[2].shadow != paired[2].lagged

    immediate, delayed = DelayCircuit(0), DelayCircuit(1)
    recent, history = immediate.reset(), delayed.reset()
    for observation, row in zip(observations, paired, strict=True):
        prior = recent
        recent, command = immediate.advance(observation, recent)
        history, lagged_command = delayed.advance(observation, history)
        np.testing.assert_array_equal(row.shadow.register[8:], prior)
        np.testing.assert_allclose(row.shadow.register[:8], recent, atol=TOL, rtol=TOL)
        np.testing.assert_allclose(row.shadow.commands, command, atol=TOL, rtol=TOL)
        np.testing.assert_array_equal(row.lagged.register, history)
        np.testing.assert_array_equal(row.lagged.commands, lagged_command)
    assert compare_delay_taps(observations) == paired


@pytest.mark.parametrize("source", [0, 7])
def test_only_forward_read_age_changes_and_both_histories_shift(source):
    shadow, lagged = MatchedDelayCircuit(1), MatchedDelayCircuit(2)
    start = shadow.reset()
    start[source] = 1.0
    successor = (source + 1) % 8
    current, _ = shadow.advance(ZERO, start)
    delayed, _ = lagged.advance(ZERO, start)
    assert current[source] == delayed[source] == pytest.approx(np.tanh(0.72), abs=TOL, rel=TOL)
    assert current[successor] == pytest.approx(np.tanh(0.12), abs=TOL, rel=TOL)
    assert delayed[successor] == 0.0
    for after in (current, delayed):
        np.testing.assert_array_equal(after[8:], start[:8])
        assert not np.shares_memory(after, start)
    second, _ = lagged.advance(ZERO, delayed)
    assert second[successor] == pytest.approx(np.tanh(0.12), abs=TOL, rel=TOL)


def test_equal_rows_are_bitwise_identical_and_only_lagged_links_read_old_values():
    shadow, lagged = MatchedDelayCircuit(1), MatchedDelayCircuit(2)
    history = np.tile([-0.8, -0.6, -0.4, -0.2, 0.2, 0.4, 0.6, 0.8], 2)
    equal = shadow.advance(DRIVE, history)
    for first, other in zip(equal, lagged.advance(DRIVE, history), strict=True):
        np.testing.assert_array_equal(first, other)
    history[8:] *= -1
    prior = history.copy()
    for first, other in zip(equal, shadow.advance(DRIVE, history), strict=True):
        np.testing.assert_array_equal(first, other)
    advanced, commands = lagged.advance(DRIVE, history)
    np.testing.assert_array_equal(history, prior)
    np.testing.assert_array_equal(advanced[8:], history[:8])
    assert np.all(advanced[:8] != equal[0][:8])
    assert not np.shares_memory(advanced, commands)


@pytest.mark.parametrize("age", (1, 2))
def test_every_component_uses_the_declared_forward_source(age):
    port: line.Circuit = MatchedDelayCircuit(age)
    state = np.linspace(-0.9, 0.9, 16)
    state.setflags(write=False)
    position, cue, movement = np.tanh(DRIVE)
    sensory = [
        0.6 * position,
        -0.6 * position,
        cue,
        -cue,
        0.8 * cue,
        -0.8 * cue,
        0.5 * movement,
        -0.5 * movement,
    ]
    hidden = np.asarray(
        [
            np.tanh(sensory[j] + 0.72 * state[j] + 0.12 * state[8 * (age - 1) + (j - 1) % 8])
            for j in range(8)
        ]
    )
    actual, command = port.advance(DRIVE, state)
    np.testing.assert_allclose(actual[:8], hidden, atol=TOL, rtol=TOL)
    np.testing.assert_allclose(command, np.tanh(hidden[:4] + 0.35 * hidden[4:]), atol=TOL, rtol=TOL)
    np.testing.assert_array_equal(actual[8:], state[:8])


@pytest.mark.parametrize("age", (1, 2))
def test_common_input_difference_contracts_across_two_ticks(age):
    arm = MatchedDelayCircuit(age)
    large = float(np.finfo(np.float64).max)
    high, low = np.ones(16), -np.ones(16)
    with np.errstate(all="raise", under="ignore"):
        for observation in ((large, 0.0, -large), DRIVE):
            high, a = arm.advance(observation, high)
            low, b = arm.advance(observation, low)
            for vector in (high, low, a, b):
                assert np.isfinite(vector).all() and np.max(np.abs(vector)) <= 1
    assert np.max(np.abs(high - low)) <= 0.84 * 2 + TOL


def test_equal_state_copy_and_pack_accounting_with_only_active_forward_age_different():
    shadow, lagged = MatchedDelayCircuit(1), MatchedDelayCircuit(2)
    coefficients = np.zeros(5)
    left, right = (arm.receipt(coefficients) for arm in (shadow, lagged))
    assert left.pop("active_recurrent_edges_by_age") == {"1": 16}
    assert right.pop("active_recurrent_edges_by_age") == {"1": 8, "2": 8}
    assert (left.pop("forward_age_ticks"), right.pop("forward_age_ticks")) == (1, 2)
    assert left == right
    assert left["state_bytes"] == shadow.reset().nbytes == lagged.reset().nbytes == 128
    assert left["history_copy_bytes_per_tick"] == left["history_bytes"] == 64
    assert left["tap_pack_bytes_per_tick"] == 128
    assert left["stored_dense_array_bytes"] == 1000
    assert left["recurrent_edges"] == 16
    left["recurrent_column_l1"].clear()
    np.testing.assert_allclose(
        lagged.receipt(coefficients)["recurrent_column_l1"], [0.84] * 8, atol=TOL, rtol=TOL
    )


def test_each_arm_can_branch_or_reset_without_modifying_another_path():
    for age in (1, 2):
        arm = MatchedDelayCircuit(age)
        start = arm.reset()
        before, _ = arm.advance(DRIVE, start)
        expected, _ = arm.advance(ZERO, before)
        alternate, other_command = arm.advance(DRIVE, before)
        alternate.fill(1.0)
        other_command.fill(-1.0)
        actual, _ = arm.advance(ZERO, before)
        np.testing.assert_array_equal(actual, expected)
        assert not np.shares_memory(actual, before) and not start.any()
        assert not arm.reset().any()


@pytest.mark.parametrize("age", (0, 3, 1.0, True, None))
def test_unsupported_forward_age_fails(age: Any):
    with pytest.raises(ValueError, match="forward age"):
        MatchedDelayCircuit(age)


@pytest.mark.parametrize("age", (1, 2))
def test_invalid_unused_or_active_history_is_refused_before_advancing(age):
    arm = MatchedDelayCircuit(age)
    for invalid in (np.nan, 1.01, -1.01, np.inf):
        state = arm.reset()
        state[-1] = invalid
        before = state.tobytes()
        with pytest.raises(ValueError):
            arm.advance(ZERO, state)
        assert state.tobytes() == before
    bad_registers: tuple[np.ndarray, ...] = (
        np.zeros(8),
        np.zeros((2, 8)),
        np.zeros(16, dtype=np.float32),
    )
    for bad in bad_registers:
        with pytest.raises(ValueError):
            arm.advance(ZERO, bad)
    with pytest.raises(ValueError):
        arm.receipt(np.zeros(4))


@pytest.mark.parametrize("bad", [(), (ZERO,) * 9, [ZERO], (ZERO, (0, 0, np.inf)), (ZERO, (0.0,))])
def test_pair_validates_the_entire_bounded_tuple_before_any_update(monkeypatch, bad: Any):
    def forbidden(*args):
        pytest.fail("invalid trace advanced a prefix")

    monkeypatch.setattr(DelayCircuit, "advance", forbidden)
    with pytest.raises(ValueError):
        compare_delay_taps(bad)
