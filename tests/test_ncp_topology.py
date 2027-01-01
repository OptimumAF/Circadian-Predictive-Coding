"""Synthetic wiring only. No simulator, package wiring or trained weights."""

from itertools import permutations

import numpy as np
import pytest

from src.core.ncp_topology import build_ncp_topology_pair

COMMAND = (1, 4, 7, 10)


def _masks():
    internal = np.zeros((12, 12), dtype=np.int32)
    sensory = np.zeros((3, 12), dtype=np.float32)
    sensory[0, 2] = -1
    internal[0, 1] = 1
    internal[10, 11] = -1
    internal[4, 4] = -1
    # Two reciprocal pairs can become a four-cycle even with the same degrees.
    internal[1, 7] = internal[7, 1] = 1
    internal[4, 10] = internal[10, 4] = 1
    return internal, sensory


@pytest.mark.parametrize("sign", [-1, 1])
def test_switch_preserves_signed_degrees_and_fixed_coordinates(sign):
    internal, sensory = _masks()
    internal *= sign
    pair = build_ncp_topology_pair(internal, sensory, command_units=COMMAND, seed=19)
    assert pair == build_ncp_topology_pair(internal, sensory, command_units=COMMAND[::-1], seed=19)
    assert pair.seed == 19 and pair.command_units == COMMAND
    assert pair.original_sha256 != pair.control_sha256
    assert len(pair.original_sha256) == len(pair.control_sha256) == 64
    np.testing.assert_array_equal(pair.original, internal)
    np.testing.assert_array_equal(pair.sensory, sensory)
    control = np.array(pair.control)
    changed = tuple(zip(*np.where(internal != control)))
    assert changed == pair.changed_edges
    assert len(changed) == 4
    assert all(i in COMMAND and j in COMMAND and i != j for i, j in changed)
    np.testing.assert_array_equal(internal.diagonal(), control.diagonal())
    for value in (-1, 1):
        for axis in (0, 1):
            np.testing.assert_array_equal(
                (internal == value).sum(axis=axis), (control == value).sum(axis=axis)
            )
    for order in permutations(COMMAND):
        assert not np.array_equal(
            internal[np.ix_(order, order)] != 0, control[np.ix_(COMMAND, COMMAND)] != 0
        )
    internal[:] = 0
    sensory[:] = 0
    assert pair.original[1][7] == sign and pair.sensory[0][2] == -1


def test_pair_hashes_bind_the_shared_sensory_mask_and_ignore_storage_dtype():
    internal, sensory = _masks()
    pair = build_ncp_topology_pair(internal, sensory, command_units=COMMAND, seed=0)
    assert pair == build_ncp_topology_pair(
        internal.astype(float), sensory.astype(np.int8), command_units=COMMAND, seed=0
    )
    sensory[0, 2] = 1
    updated = build_ncp_topology_pair(internal, sensory, command_units=COMMAND, seed=0)
    assert (updated.original, updated.control) == (pair.original, pair.control)
    assert updated.original_sha256 != pair.original_sha256
    assert updated.control_sha256 != pair.control_sha256


def test_seed_selects_between_feasible_switches_but_never_relaxes_signs():
    internal, sensory = _masks()
    controls = {
        build_ncp_topology_pair(internal, sensory, command_units=COMMAND, seed=seed).changed_edges
        for seed in range(8)
    }
    assert len(controls) == 4
    # Only the two positive forward edges or the two negative reverse edges can swap.
    internal[7, 1] = internal[10, 4] = -1
    for seed in range(8):
        pair = build_ncp_topology_pair(internal, sensory, command_units=COMMAND, seed=seed)
        assert pair.changed_edges in (
            ((1, 7), (1, 10), (4, 7), (4, 10)),
            ((7, 1), (7, 4), (10, 1), (10, 4)),
        )


@pytest.mark.parametrize(
    "edges",
    [
        [],
        [(1, 7, 1), (4, 10, 1)],  # The switch only exchanges node names.
        # Both routes from two reciprocal pairs to a four-cycle mix signs.
        [(1, 7, 1), (7, 1, 1), (4, 10, -1), (10, 4, -1)],
        # Every otherwise valid switch would overwrite occupied destinations.
        [
            (1, 7, 1),
            (7, 1, 1),
            (4, 10, 1),
            (10, 4, 1),
            (1, 10, -1),
            (10, 1, -1),
            (1, 4, -1),
            (4, 1, -1),
        ],
        [(1, 7, 1), (7, 4, 1)],  # Would change a diagonal.
        [(1, 7, 1), (1, 4, 1)],  # Same sender.
        [(1, 7, 1), (4, 7, 1)],  # Same receiver.
    ],
)
def test_no_distinct_control_fails_without_relaxing_the_rules(edges):
    internal, sensory = _masks()
    internal[np.ix_(COMMAND, COMMAND)] = 0
    for i, j, sign in edges:
        internal[i, j] = sign
    with pytest.raises(ValueError, match="no distinct"):
        build_ncp_topology_pair(internal, sensory, command_units=COMMAND, seed=1)


@pytest.mark.parametrize(
    "units", [(0, 1, 2), (0, 1, 1, 2), (-1, 1, 2, 3), (1, 2, 3, 12), (True, 2, 3, 4)]
)
def test_command_roles_must_be_four_distinct_valid_indices(units):
    with pytest.raises(ValueError, match="command"):
        build_ncp_topology_pair(*_masks(), command_units=units, seed=0)


@pytest.mark.parametrize("seed", [True, -1, 2.0])
def test_invalid_seed_is_refused(seed):
    with pytest.raises(ValueError, match="seed"):
        build_ncp_topology_pair(*_masks(), command_units=COMMAND, seed=seed)


@pytest.mark.parametrize("bad", [2, 0.5, np.nan, np.inf])
def test_both_masks_require_signed_adjacencies(bad):
    internal, sensory = _masks()
    invalid = internal.astype(float)
    invalid[11, 0] = bad
    with pytest.raises(ValueError, match="internal"):
        build_ncp_topology_pair(invalid, sensory, command_units=COMMAND, seed=1)
    sensory[2, 11] = bad
    with pytest.raises(ValueError, match="sensory"):
        build_ncp_topology_pair(internal, sensory, command_units=COMMAND, seed=1)


def test_invalid_mask_shapes_and_boolean_wiring_are_rejected():
    internal, sensory = _masks()
    for bad in (internal[:11], internal.astype(bool), internal.astype(complex)):
        with pytest.raises(ValueError, match="internal"):
            build_ncp_topology_pair(bad, sensory, command_units=COMMAND, seed=0)
    with pytest.raises(ValueError, match="sensory"):
        build_ncp_topology_pair(internal, sensory.T, command_units=COMMAND, seed=0)
