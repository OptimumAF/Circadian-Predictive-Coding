"""Tiny software controls for synchronous ownership and tick-bound restart."""

from dataclasses import replace
from struct import pack

import numpy as np
import pytest

from src.core.partitioned_recurrence import PartitionedRecurrence, _manifest
from src.core.sparse_recurrence import SparseRecurrence


def inputs():
    # Interleave destinations deliberately. Destination 3 has no inputs.
    return dict(
        width=5,
        sources=np.array([0, 4, 1, 1, 4, 2, 0, 2], dtype=np.int64),
        destinations=np.array([2, 0, 1, 4, 2, 2, 0, 4], dtype=np.int64),
        weights=np.array([0.5, -0.7, 0.1, 0.6, -0.3, 0.2, 0.9, -0.8]),
        drives=np.array(
            [
                [0.1, 0.2, 0.3, -0.4, 0.5],
                [0.5, -0.1, 0.2, 0.3, -0.1],
                [-0.3, 0.1, 0.0, 0.4, 0.2],
            ]
        ),
        initial=np.array([0.3, -0.5, 0.2, 0.6, -0.8]),
    )


def reference(ticks):
    data = inputs()
    state = data.pop("initial")
    drives = data.pop("drives")
    circuit = SparseRecurrence(**data)
    states = [state]
    for tick in range(ticks):
        state = np.tanh(circuit.project(state) + drives[tick % 3])
        states.append(state)
    return states


@pytest.mark.parametrize(("owners", "remote"), [(1, 0), (2, 3), (3, 5), (5, 5)])
def test_each_tick_uses_the_old_vector_across_all_destination_cuts(owners, remote):
    data = inputs()
    runner = PartitionedRecurrence(**data, owners=owners)
    assert runner.graph_bytes == 8 * 24
    assert runner.remote_edges == remote
    # Mutate every borrowed input and public state copy after construction.
    for name in ("initial", "drives", "sources", "destinations", "weights"):
        data[name].fill(0)
    runner.state.fill(-1)
    for tick, expected in enumerate(reference(6)):
        if tick:
            runner.advance()
        assert runner.next_tick == tick
        np.testing.assert_allclose(runner.state, expected, rtol=1e-12, atol=1e-12)
        assert runner.checkpoint().payload_bytes == 72 + 12 * owners + 5 * 8


def test_reduction_retains_the_original_order_of_incoming_edges():
    data = inputs()
    data["initial"].fill(1)
    data["weights"][[0, 4, 5]] = [1e20, -1e20, 1]
    runner = PartitionedRecurrence(**data, owners=3)
    runner.advance()
    assert runner.state[2] == pytest.approx(np.tanh(1.3), rel=1e-12, abs=1e-12)


def test_interrupted_successor_leaves_verified_predecessor_available_for_replay():
    serial = reference(6)
    writer = PartitionedRecurrence(**inputs(), owners=3)
    writer.advance()
    writer.advance()
    prior = writer.checkpoint()
    writer.advance()
    successor = writer.checkpoint()
    reader = PartitionedRecurrence(**inputs(), owners=3)
    reader.restore(prior)
    incomplete = replace(successor, shards=successor.shards[:-1])
    with pytest.raises(ValueError, match="incompatible"):
        reader.restore(incomplete)
    assert reader.checkpoint() == prior
    for tick in range(2, 7):
        if tick > 2:
            reader.advance()
        assert reader.next_tick == tick
        np.testing.assert_allclose(reader.state, serial[tick], rtol=1e-12, atol=1e-12)
        if tick == 3:
            assert reader.checkpoint() == successor


def test_reject_inconsistent_shards_and_manifest_before_installation():
    runner = PartitionedRecurrence(**inputs(), owners=2)
    start = runner.checkpoint()
    runner.advance()
    saved = runner.checkpoint()
    left, right = saved.shards
    for broken in (
        replace(saved, shards=(left, start.shards[1])),
        replace(saved, shards=(left, right[:-1])),
        replace(saved, shards=(left, right[:-1] + bytes([right[-1] ^ 1]))),
        replace(saved, shards=(bytearray(left), right)),
        replace(saved, next_tick=True),
        replace(saved, next_tick=2**64),
        replace(saved, next_tick=-1),
        replace(saved, digest=b"x" * 32),
        replace(saved, plan=b"x" * 32),
    ):
        with pytest.raises(ValueError):
            runner.restore(broken)
        assert runner.checkpoint() == saved


def test_equal_width_shards_refuse_permutation_and_cross_generation_substitution():
    runner = PartitionedRecurrence(**inputs(), owners=5)
    before = runner.checkpoint()
    runner.advance()
    current = runner.checkpoint()
    for bad in (current.shards[::-1], current.shards[:-1] + before.shards[-1:]):
        # Even a fresh aggregate digest cannot make inconsistent tick/owner headers valid.
        updated = _manifest(current.plan, current.next_tick, bad)
        with pytest.raises(ValueError, match="shard"):
            runner.restore(replace(current, shards=bad, digest=updated))
        assert runner.checkpoint() == current


@pytest.mark.parametrize("field", ["initial", "drives", "weights", "order", "layout"])
def test_restart_rejects_a_different_reference_problem_or_layout(field):
    source = PartitionedRecurrence(**inputs(), owners=3)
    source.advance()
    data = inputs()
    if field == "order":
        for key in ("weights", "sources", "destinations"):
            data[key] = data[key][::-1]
    elif field != "layout":
        data[field].flat[0] += 1
    target = PartitionedRecurrence(**data, owners=2 if field == "layout" else 3)
    before = target.checkpoint()
    with pytest.raises(ValueError, match="plan"):
        target.restore(source.checkpoint())
    assert target.checkpoint() == before


def test_projection_and_drive_overflow_leave_the_entire_tick_uncommitted():
    # Both failures occur in the last destination after earlier regions succeeded.
    for initial, drive in [(2.0, 0.0), (1.0, np.finfo(float).max)]:
        data = inputs()
        data["initial"][1] = initial
        data["weights"][3] = np.finfo(float).max
        data["drives"][0, 4] = drive
        runner = PartitionedRecurrence(**data, owners=3)
        before = runner.checkpoint()
        with pytest.raises(FloatingPointError):
            runner.advance()
        assert runner.checkpoint() == before


def test_end_of_tick_range_refuses_wrap_and_nonfinite_records():
    runner = PartitionedRecurrence(**inputs(), owners=2)
    initial = runner.checkpoint()
    left, right = initial.shards
    corrupted = (left, right[:-8] + np.array([np.nan]).tobytes())
    invalid = replace(initial, shards=corrupted, digest=_manifest(initial.plan, 0, corrupted))
    with pytest.raises(ValueError, match="finite"):
        runner.restore(invalid)
    assert runner.checkpoint() == initial
    end = 2**64 - 1
    shards = tuple(pack("<Q", end) + piece[8:] for piece in initial.shards)
    terminal = replace(
        initial, next_tick=end, shards=shards, digest=_manifest(initial.plan, end, shards)
    )
    runner.restore(terminal)
    with pytest.raises(ValueError, match="overflow"):
        runner.advance()
    assert runner.checkpoint() == terminal


@pytest.mark.parametrize(
    "changes",
    [
        {"owners": True},
        {"owners": 0},
        {"owners": 6},
        {"drives": np.zeros((0, 5))},
        {"drives": np.zeros((1, 4))},
        {"drives": np.full((1, 5), np.inf)},
        {"drives": np.zeros((1, 5), dtype=np.float32)},
        {"initial": np.full(5, np.nan)},
        {"sources": np.array([4, 4, 1, 1, 4, 2, 0, 2], dtype=np.int64)},
        {"width": False},
    ],
)
def test_global_validation_precedes_any_consumer_work(changes):
    with pytest.raises(ValueError):
        PartitionedRecurrence(**({"owners": 3} | inputs() | changes))
