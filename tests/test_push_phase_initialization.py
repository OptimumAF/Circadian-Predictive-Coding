"""Matched phase fork state and literal SGD exposure."""

from dataclasses import replace

import numpy as np
import pytest

from scripts import push_cube_continuation_study as study
from src.adapters import numpy_continuous_bc as bp
from src.core import continuous_bc as core
from src.core.observation_standardization import ObservationStandardization
from test_push_frozen_seeds import controlled_bp


def literal_source():
    owner = controlled_bp()
    parameters = (
        np.arange(24, dtype=np.float64).reshape(12, 2) / 64,
        np.array([0.125, -0.25]),
        np.arange(8, dtype=np.float64).reshape(2, 4) / 16,
        np.array([0.0625, -0.125, 0.25, -0.125]),
    )
    velocity = tuple(np.full_like(array, -0.0625) for array in parameters)
    owner._state = replace(owner._state, parameters=parameters, velocity=velocity)
    return owner


@pytest.fixture(scope="module", autouse=True)
def work_ledger():
    original = core._forward
    counts: list[tuple[int, ...]] = []

    def metered(features, *args, **kwargs):
        assert len(counts) < 4
        counts.append(features.shape)
        return original(features, *args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("phase initialization reached RNG or random model initialization")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(core, "_forward", metered)
        patch.setattr(np.random, "default_rng", forbidden)
        patch.setattr(bp.NumpyContinuousBCLearner, "__init__", forbidden)
        yield
    assert sorted(counts) == [(2, 12), (2, 17), (5, 12), (5, 17)]


def test_should_keep_state_and_initial_commands_matched_and_owned():
    source = literal_source()
    before, owners = source.snapshot_state(), source._full_source_owners()
    base, phase = source.fork(), study.fork_push_phase_policy(source)
    initial = phase.snapshot_state()
    assert initial.policy == replace(before.policy, spec=study.push_cube_phase_spec())
    assert (initial.completed_updates, initial.training_examples) == (40, 2776)
    for original, ordinary, augmented in (
        (source._state.parameters, base._state.parameters, phase._state.parameters),
        (source._state.velocity, base._state.velocity, phase._state.velocity),
    ):
        for index, (old, control, extended) in enumerate(
            zip(original, ordinary, augmented, strict=True)
        ):
            np.testing.assert_array_equal(old, control)
            np.testing.assert_array_equal(old, extended[:12] if index == 0 else extended)
            assert not np.shares_memory(old, control)
            assert not np.shares_memory(old, extended)
            assert not np.shares_memory(control, extended)
        np.testing.assert_array_equal(augmented[0][12:], np.zeros((5, 2)))

    inputs = np.arange(60, dtype=np.float64).reshape(5, 12) / 64
    expanded = np.column_stack((inputs, np.eye(5)))
    base_commands = base.predict(inputs)
    phase_commands = phase.predict(expanded)
    np.testing.assert_array_equal(
        base_commands.astype(np.float32), phase_commands.astype(np.float32)
    )
    source._require_full_source(before, owners)


def test_should_learn_active_phase_weights_without_changing_other_phase_rows_or_source():
    source = literal_source()
    before, owners = source.snapshot_state(), source._full_source_owners()
    base, phase = source.fork(), study.fork_push_phase_policy(source)
    inputs = np.arange(24, dtype=np.float64).reshape(2, 12) / 32
    targets = np.array([[0.0, -0.25, 0.5, -1.0], [0.0, -0.5, 0.25, -1.0]])
    expanded = np.column_stack((inputs, np.eye(5)[[0, 3]]))

    assert (
        base.train_batch(inputs, targets).definition
        == phase.train_batch(expanded, targets).definition
    )

    ordinary, augmented = base.snapshot_state(), phase.snapshot_state()
    assert (ordinary.completed_updates, ordinary.training_examples) == (41, 2778)
    assert (augmented.completed_updates, augmented.training_examples) == (41, 2778)
    for first, second in (
        (ordinary.parameters, augmented.parameters),
        (ordinary.velocity, augmented.velocity),
    ):
        np.testing.assert_allclose(first[0], second[0][:12], rtol=0.0, atol=1e-15)
        for old, new in zip(first[1:], second[1:], strict=True):
            np.testing.assert_allclose(old, new, rtol=0.0, atol=1e-15)
        assert np.any(second[0][12] != 0.0) and np.any(second[0][15] != 0.0)
        np.testing.assert_array_equal(second[0][[13, 14, 16]], np.zeros((3, 2)))
    source._require_full_source(before, owners)


@pytest.mark.parametrize("fault", ["type", "width", "role", "standardized"])
def test_should_refuse_unsupported_phase_initialization(fault):
    if fault == "type":
        with pytest.raises(ValueError, match="exact TRAIN TS12"):
            study.fork_push_phase_policy(object())  # type: ignore[arg-type]
        return
    source = literal_source()
    if fault == "width":
        source = study.fork_push_phase_policy(source)
    elif fault == "role":
        source._policy = replace(source._policy, training_role="probe_train")
    else:
        transform = ObservationStandardization((0.0,) * 12, (1.0,) * 12, 2)
        source._policy = replace(source._policy, observation_standardization=transform)
    source._state = replace(source._state, policy=source._policy)
    with pytest.raises(ValueError, match="unstandardized TRAIN TS12"):
        study.fork_push_phase_policy(source)
