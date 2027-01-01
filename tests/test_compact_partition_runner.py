"""Invented five-unit controls for the opt-in runner and the original v1 codec."""

from dataclasses import replace
from hashlib import sha256
from math import tanh
from struct import pack
import sys

import numpy as np
import pytest

from src.adapters.partition_checkpoint_codec import (
    encode_partition,
    partition_frame_size,
    restore_partition,
)
from src.core.partitioned_recurrence import PartitionCheckpoint, PartitionedRecurrence


def _inputs():
    # The cuts are [0,1), [1,3), [3,5). There is no link into the second owner.
    return (
        np.array([4, 1, 2, 4, 3, 0], dtype=np.int64),
        np.array([0, 4, 0, 3, 0, 4], dtype=np.int64),
        np.array([2.0**54, -0.25, -(2.0**54), 0.5, 1.0, 0.25]),
        np.array([[0.0, -0.375, 0.625, -0.125, -0.125], [0.25, -0.125, 0.375, 0.0, 0.5]]),
        np.array([0.5, -0.5, 1.0, 1.0, 1.0]),
    )


def _signed(plan, tick, shards):
    digest = sha256(plan + pack("<Q", tick) + b"".join(shards)).digest()
    return PartitionCheckpoint(plan, tick, shards, digest)


def _literal_checkpoint(plan, tick, state):
    # Independent v1 layout. The state bytes are native, owner headers are little endian.
    return _signed(
        plan,
        tick,
        (
            pack("<QI", tick, 0) + state[:1].tobytes(),
            pack("<QI", tick, 1) + state[1:3].tobytes(),
            pack("<QI", tick, 2) + state[3:].tobytes(),
        ),
    )


def _frame(saved):
    order = b"L" if sys.byteorder == "little" else b"B"
    header = pack(
        "<4sBcHHQ32s32s", b"PREC", 1, order, 5, 3, saved.next_tick, saved.plan, saved.digest
    )
    return header + b"".join(saved.shards)


def _resume(target, data, expected):
    restore_partition(
        target,
        data,
        width=5,
        owners=3,
        expected_plan=expected.plan,
        expected_tick=expected.next_tick,
        expected_digest=expected.digest,
    )


@pytest.mark.parametrize("source_backend", ["full", "compact"])
def test_version_one_handoff_in_either_direction_preserves_bytes_and_drive_phase(
    monkeypatch, source_backend
):
    arrays = _inputs()
    binding = sha256(b"partitioned-sparse-tanh-f64-v1" + pack("<IIII", 5, 3, 6, 2))
    for array in arrays:
        binding.update(array.tobytes())
    if source_backend == "full":
        source = PartitionedRecurrence(5, *arrays, owners=3)
        receiver_backend = "compact"
    else:
        source = PartitionedRecurrence(5, *arrays, owners=3, backend="compact")
        receiver_backend = "full"
    target = PartitionedRecurrence(5, *_inputs(), owners=3, backend=receiver_backend)
    assert source.backend == source_backend and target.backend == receiver_backend
    assert source.checkpoint() == _literal_checkpoint(binding.digest(), 0, arrays[-1])
    for runner in (source, target):
        assert runner.owner_edge_counts == (3, 0, 3)
        assert runner.remote_edges == 5
        assert runner.graph_bytes == 6 * 24
        widths = (1, 0, 2) if runner.backend == "compact" else (5, 5, 5)
        assert runner.owner_output_widths == widths

    # Change every caller-owned input after construction, including the drive cycle.
    for array in arrays:
        array.fill(0)
    observed: list[int] = []
    original = np.bincount

    def recording(*args, **options):
        result = original(*args, **options)
        observed.append(result.size)
        return result

    with monkeypatch.context() as local:
        local.setattr(np, "bincount", recording)
        source.advance()
    assert observed == ([1, 2] if source_backend == "compact" else [5, 5])

    # Destination zero sees +2**54, -2**54, +1 in that order. A source sort
    # would lose the unit. Lane four still consumes the prior lane zero.
    expected_state = [tanh(x) for x in (1.0, -0.375, 0.625, 0.375, 0.125)]
    np.testing.assert_allclose(source.state, expected_state, rtol=2e-15, atol=0.0)
    expected = _literal_checkpoint(binding.digest(), 1, source.state)
    assert source.checkpoint() == expected
    assert expected.payload_bytes == 148
    frame = encode_partition(source)
    assert frame == _frame(expected) and len(frame) == partition_frame_size(5, 3) == 158
    _resume(target, frame, expected)
    assert target.checkpoint() == expected and target.backend == receiver_backend

    for tick, drive in ((2, (-0.125, 0.375)), (3, (-0.375, 0.625))):
        source.advance()
        target.advance()
        assert source.next_tick == target.next_tick == tick
        assert target.state.tobytes() == source.state.tobytes()
        np.testing.assert_allclose(
            target.state[1:3], [tanh(x) for x in drive], rtol=2e-15, atol=0.0
        )
        assert encode_partition(source) == encode_partition(target)


def test_entirely_empty_graph_still_activates_every_owner_from_the_drive():
    commands = np.array([[0.5, -0.75, 0.0, 0.25, 0.875]])
    runner = PartitionedRecurrence(
        5,
        np.array([], dtype=np.int64),
        np.array([], dtype=np.int64),
        np.array([], dtype=np.float64),
        commands,
        np.array([0.0, 0.0, 0.5, -0.5, 1.0]),
        owners=3,
        backend="compact",
    )
    assert runner.graph_bytes == runner.remote_edges == 0
    assert runner.owner_output_widths == runner.owner_edge_counts == (0, 0, 0)
    runner.advance()
    np.testing.assert_allclose(runner.state, [tanh(x) for x in commands[0]], rtol=2e-15, atol=0.0)
    assert runner.next_tick == 1


@pytest.mark.parametrize("stage", ["projection", "drive"])
def test_late_arithmetic_refusal_preserves_the_preceding_nonzero_generation(stage):
    # The first tick is safe. On the second tick only the final owner overflows,
    # either by adding two products or adding the drive to a finite projection.
    huge = 1.6e308
    runner = PartitionedRecurrence(
        5,
        np.array([0, 1, 2, 3], dtype=np.int64),
        np.array([0, 1, 4, 4], dtype=np.int64),
        np.array([1.0, 0.5, huge, huge if stage == "projection" else 0.0]),
        np.array(
            [
                [0.5, 0.25, 2.0, 2.0, 0.0],
                [-0.25, 0.0, 0.0, 0.0, 0.0 if stage == "projection" else huge],
            ]
        ),
        np.zeros(5),
        owners=3,
        backend="compact",
    )
    runner.advance()
    prior = runner.checkpoint()
    assert prior.next_tick == 1
    with pytest.raises(ValueError if stage == "projection" else FloatingPointError):
        runner.advance()
    assert runner.checkpoint() == prior and runner.next_tick == 1


def test_rejected_bindings_and_malformed_generations_never_change_live_state():
    source = PartitionedRecurrence(5, *_inputs(), owners=3)
    target = PartitionedRecurrence(5, *_inputs(), owners=3, backend="compact")
    source.advance()
    saved = source.checkpoint()
    prior = target.checkpoint()
    left, middle, right = saved.shards
    damaged = right[:-1] + bytes([right[-1] ^ 1])
    invalid = source.state
    invalid[4] = np.nan
    # Give the bad order and NaN their own matching manifests. Merely testing
    # stale digests would not exercise the owner or final finite-state checks.
    bad = (
        replace(saved, next_tick=True),
        replace(saved, plan=bytes(32)),
        replace(saved, shards=(left, middle)),
        replace(saved, shards=(left, middle, damaged)),
        _signed(saved.plan, 1, (left, right, middle)),
        _literal_checkpoint(saved.plan, 1, invalid),
    )
    for candidate in bad:
        with pytest.raises(ValueError):
            target.restore(candidate)
        assert target.checkpoint() == prior

    frame = _frame(saved)
    for data, pin in (
        (frame[:-1], saved),
        (b"!" + frame[1:], saved),
        (frame, prior),
        (frame[:-1] + damaged[-1:], saved),
    ):
        with pytest.raises(ValueError):
            _resume(target, data, pin)
        assert target.checkpoint() == prior


def test_restored_final_uint64_generation_is_readable_but_cannot_wrap():
    target = PartitionedRecurrence(5, *_inputs(), owners=3, backend="compact")
    plan = target.checkpoint().plan
    final = _literal_checkpoint(plan, 2**64 - 1, np.array([0.0, 0.5, -0.5, 0.25, -0.25]))
    _resume(target, _frame(final), final)
    assert target.checkpoint() == final
    with pytest.raises(ValueError, match="uint64"):
        target.advance()
    assert target.checkpoint() == final


class _BackendAlias(str):
    pass


@pytest.mark.parametrize("backend", [None, True, "compact ", _BackendAlias("compact")])
def test_backend_requires_an_explicit_exact_label(backend):
    with pytest.raises(ValueError, match="backend"):
        PartitionedRecurrence(5, *_inputs(), owners=3, backend=backend)


@pytest.mark.parametrize("fault", ["duplicate", "outside"])
def test_compact_setup_keeps_global_graph_admission_before_renumbering(fault):
    sources, destinations, weights, drives, initial = _inputs()
    if fault == "duplicate":
        sources[-1] = 1  # Repeat the earlier 1 -> 4 across interleaved records.
    else:
        sources[-1] = 5
    with pytest.raises(ValueError):
        PartitionedRecurrence(
            5, sources, destinations, weights, drives, initial, owners=3, backend="compact"
        )
