"""Measure logical detached payload from validation only, with literal buffers."""

from dataclasses import replace

import numpy as np
import pytest

from src.adapters import numpy_continuous_bc as adapter
from src.core import continuous_bc as core
from src.core.continuous_demonstration import ContinuousActionSpec


def _copying_reference(self, before, native_state, native_policy) -> None:
    if self._state is not native_state or self._policy is not native_policy:
        raise RuntimeError("head update source owner was replaced")
    actual = adapter._snapshot(self._state, adapter._policy(self._policy))
    if (
        actual.policy != before.policy
        or actual.completed_updates != before.completed_updates
        or actual.training_examples != before.training_examples
        or any(
            not np.array_equal(a, b)
            for a, b in zip(
                actual.parameters + actual.velocity,
                before.parameters + before.velocity,
                strict=True,
            )
        )
    ):
        raise RuntimeError("head update changed its source before commit")


def _state(policy):
    return adapter.ContinuousBCSnapshot(
        policy,
        (np.zeros((2, 2)), np.zeros(2), np.zeros((2, 4)), np.zeros(4)),
        (np.ones((2, 2)), np.ones(2), np.ones((2, 4)), np.ones(4)),
        1,
        2,
    )


def _assert_detached(live, witness):
    assert live.policy == witness.policy
    assert live.completed_updates == witness.completed_updates
    assert live.training_examples == witness.training_examples
    for original, detached in zip(
        live.parameters + live.velocity, witness.parameters + witness.velocity, strict=True
    ):
        assert np.array_equal(original, detached)
        assert not np.shares_memory(original, detached)


@pytest.fixture
def owner():
    policy = adapter.ContinuousBCPolicy(
        ContinuousActionSpec(2, ("x", "y", "z", "normalized_gripper"), (-1.0,) * 4, (1.0,) * 4),
        hidden_dim=2,
    )
    owner = object.__new__(adapter.NumpyContinuousBCLearner)
    owner._policy = policy
    owner._state = _state(policy)
    return owner


@pytest.mark.parametrize("copy_arrays", [True, False])
def test_head_guard_copy_payload(owner, monkeypatch, copy_arrays):
    validate = core._array
    attempts = []
    copies = []

    def record(value, shape, name, *, copy=True):
        attempts.append(shape)
        result = validate(value, shape, name, copy=copy)
        if result is not value:
            assert not np.shares_memory(result, value)
            copies.append(result.nbytes)
        return result

    monkeypatch.setattr(core, "_array", record)
    policy = owner._policy
    before = _state(policy)
    _assert_detached(owner._state, before)

    def counts():
        result = len(attempts), len(copies), sum(copies)
        attempts.clear()
        copies.clear()
        return result

    guard = (
        _copying_reference if copy_arrays else adapter.NumpyContinuousBCLearner._require_head_source
    )
    state = owner._state
    for _ in range(4):
        guard(owner, before, state, policy)
        assert counts() == ((8, 8, 288) if copy_arrays else (8, 0, 0))
        _assert_detached(owner._state, before)

    owner._state = replace(state)
    with pytest.raises(RuntimeError, match="owner was replaced"):
        guard(owner, before, state, policy)
    assert counts() == (0, 0, 0)

    owner._state = replace(_state(policy), completed_updates=True)
    with pytest.raises(ValueError, match="completed_updates"):
        guard(owner, before, owner._state, policy)
    assert counts() == (0, 0, 0)

    owner._state = _state(policy)
    owner._state.parameters[0][0, 0] = 0.125
    with pytest.raises(RuntimeError, match="changed its source"):
        guard(owner, before, owner._state, policy)
    assert counts() == ((8, 8, 288) if copy_arrays else (8, 0, 0))

    owner._state = _state(policy)
    owner._state.velocity[3][0] = np.nan
    with pytest.raises(ValueError, match="finite float64 ndarray"):
        guard(owner, before, owner._state, policy)
    assert counts() == ((8, 7, 256) if copy_arrays else (8, 0, 0))

    owner._state = state
    public = owner.snapshot_state()
    assert counts() == (8, 8, 288)
    _assert_detached(state, public)


def _outcome(guard, owner, witness, state, policy):
    try:
        guard(owner, witness, state, policy)
    except (RuntimeError, ValueError) as error:
        return type(error), str(error)
    return None


@pytest.mark.parametrize(
    "change",
    [*range(8), "completed_updates", "training_examples", "policy", "policy_owner", "none"],
)
def test_head_guard_matches_copying_reference_without_changing_live_state(owner, change):
    state = owner._state
    policy = owner._policy
    witness = _state(policy)
    arrays = state.parameters + state.velocity
    if isinstance(change, int):
        arrays[change].flat[-1] += 0.125
    elif change == "policy_owner":
        owner._policy = replace(policy)
    elif change == "policy":
        owner._policy = replace(policy, momentum=0.5)
        owner._state = state = replace(state, policy=owner._policy)
        policy = owner._policy
    elif change != "none":
        owner._state = state = replace(state, **{change: getattr(state, change) + 1})

    saved = tuple(a.tobytes() for a in arrays)
    live_policy = owner._policy
    expected = _outcome(_copying_reference, owner, witness, state, policy)
    assert (expected is None) == (change == "none")
    assert (
        _outcome(
            adapter.NumpyContinuousBCLearner._require_head_source, owner, witness, state, policy
        )
        == expected
    )
    assert owner._state is state
    assert owner._policy is live_policy
    for original, current in zip(arrays, state.parameters + state.velocity, strict=True):
        assert original is current
    assert tuple(a.tobytes() for a in arrays) == saved
    _assert_detached(_state(witness.policy), witness)


def test_head_guard_preserves_exact_continuation_from_literal_checkpoint(owner):
    policy = owner._policy
    state = replace(owner._state, completed_updates=3, training_examples=7)
    owner._state = state
    for index, array in enumerate(state.parameters + state.velocity):
        array.flat[0] = (index + 1) / 16
        array.flat[-1] = -0.0
    witness = owner.snapshot_state()
    for guard in (_copying_reference, adapter.NumpyContinuousBCLearner._require_head_source):
        guard(owner, witness, state, policy)
        continued = owner.snapshot_state()
        _assert_detached(state, continued)
        _assert_detached(witness, continued)
        for prior, current in zip(
            witness.parameters + witness.velocity,
            continued.parameters + continued.velocity,
            strict=True,
        ):
            assert prior.tobytes() == current.tobytes()
