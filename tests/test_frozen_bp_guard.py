"""Literal state admission and ownership checks for the frozen BP guard."""

from dataclasses import replace

import numpy as np
import pytest

from src.adapters import continuous_probe
from src.adapters.numpy_continuous_bc import (
    ContinuousBCPolicy,
    ContinuousBCSnapshot,
    NumpyContinuousBCLearner,
)
from src.core import continuous_bc as bc
from src.core.continuous_demonstration import ContinuousActionSpec


@pytest.fixture
def owner() -> NumpyContinuousBCLearner:
    policy = ContinuousBCPolicy(
        ContinuousActionSpec(2, ("x", "y", "z", "normalized_gripper"), (-1.0,) * 4, (1.0,) * 4),
        hidden_dim=2,
        binary_gripper_axis=3,
    )
    owner = object.__new__(NumpyContinuousBCLearner)
    owner._policy = policy
    owner._state = ContinuousBCSnapshot(
        policy,
        (np.zeros((2, 2)), np.zeros(2), np.zeros((2, 4)), np.zeros(4)),
        (np.ones((2, 2)), np.ones(2), np.ones((2, 4)), np.ones(4)),
        1,
        2,
    )
    return owner


def test_should_validate_frozen_source_and_keep_public_snapshots_forks_and_restores_detached(owner):
    before = owner.snapshot_state()
    owner._require_full_source(before, owner._full_source_owners())
    forked = owner.fork()
    restored = owner.fork()
    restored.restore_state(before)
    for original, witness, child, restored_array in zip(
        owner._state.parameters + owner._state.velocity,
        before.parameters + before.velocity,
        forked._state.parameters + forked._state.velocity,
        restored._state.parameters + restored._state.velocity,
        strict=True,
    ):
        assert all(np.array_equal(original, a) for a in (witness, child, restored_array))
        assert all(not np.shares_memory(original, a) for a in (witness, child, restored_array))
        assert not np.shares_memory(witness, restored_array)


def test_should_validate_the_existing_witness_during_a_check_only_probe_guard(owner):
    witness = owner.snapshot_state()
    continuous_probe._require_native_state(owner, NumpyContinuousBCLearner, witness)

    # True compares equal to the valid count of one, but it is not a count.
    malformed = replace(witness, completed_updates=True)
    with pytest.raises(ValueError, match="completed_updates"):
        continuous_probe._require_native_state(owner, NumpyContinuousBCLearner, malformed)


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("dtype", "finite float64 ndarray"),
        ("nonfinite", "finite float64 ndarray"),
        ("shape", "finite float64 ndarray"),
        ("hidden", "hidden shape"),
        ("counter_type", "completed_updates"),
        ("counter_range", "counters are inconsistent"),
        ("policy", "policy differs"),
    ],
)
def test_should_reject_malformed_state_even_when_its_current_owners_match(owner, fault, message):
    before = owner.snapshot_state()
    if fault == "dtype":
        owner._state.velocity[0].dtype = np.dtype(np.int64)
    elif fault == "nonfinite":
        owner._state.parameters[0][0, 0] = np.nan
    elif fault == "shape":
        owner._state.velocity[1].shape = (1, 2)
    elif fault == "hidden":
        object.__setattr__(
            owner._state,
            "parameters",
            (np.zeros((2, 3)), np.zeros(3), np.zeros((3, 4)), np.zeros(4)),
        )
    elif fault == "counter_type":
        object.__setattr__(owner._state, "completed_updates", True)
    elif fault == "counter_range":
        object.__setattr__(owner._state, "training_examples", 0)
    else:
        owner._policy = replace(owner._policy, learning_rate=0.02)

    with pytest.raises(ValueError, match=message):
        owner._require_full_source(before, owner._full_source_owners())


@pytest.mark.parametrize("field", ["parameters", "velocity"])
def test_should_reject_in_place_edits_to_valid_arrays(owner, field):
    before = owner.snapshot_state()
    owners = owner._full_source_owners()
    getattr(owner._state, field)[0][0, 0] += 0.125
    with pytest.raises(RuntimeError, match="source changed before commit"):
        owner._require_full_source(before, owners)


@pytest.mark.parametrize("field", ["parameters", "velocity"])
def test_should_reject_equal_replacement_during_validation(owner, field, monkeypatch):
    before = owner.snapshot_state()
    owners = owner._full_source_owners()
    original = bc._array
    last = owner._state.velocity[-1]

    def validate_then_replace(value, *args, **kwargs):
        result = original(value, *args, **kwargs)
        if value is last:
            object.__setattr__(
                owner._state, field, tuple(a.copy() for a in getattr(owner._state, field))
            )
        return result

    monkeypatch.setattr(bc, "_array", validate_then_replace)
    with pytest.raises(RuntimeError, match="source native owner replaced"):
        owner._require_full_source(before, owners)


def test_should_revalidate_detached_policy_after_array_checks(owner, monkeypatch):
    before = owner.snapshot_state()
    owners = owner._full_source_owners()
    original = bc._parameters

    def validate_then_mutate(values, spec, *args, **kwargs):
        result = original(values, spec, *args, **kwargs)
        if values is owner._state.velocity:
            object.__setattr__(spec, "observation_dim", True)
        return result

    monkeypatch.setattr(bc, "_parameters", validate_then_mutate)
    with pytest.raises(ValueError, match="observation_dim"):
        owner._require_full_source(before, owners)
    assert owner._policy.spec.observation_dim == 2
