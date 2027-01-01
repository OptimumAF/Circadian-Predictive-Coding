"""Small literal controls for framed, same-host partition recovery."""

from hashlib import sha256
from struct import pack
import sys

import numpy as np
import pytest

from src.adapters.partition_checkpoint_codec import (
    encode_partition,
    partition_frame_size,
    restore_partition,
)
from src.core.partitioned_recurrence import PartitionedRecurrence


def runner(owners=2, weight=0.75):
    return PartitionedRecurrence(
        5,
        np.array([0, 3], dtype=np.int64),
        np.array([3, 0], dtype=np.int64),
        np.array([weight, -0.25]),
        np.array([[0.1, 0.0, -0.1, 0.2, 0.3], [-0.2, 0.1, 0.3, 0.4, 0.0]]),
        np.array([0.2, -0.4, 0.1, 0.5, 0.3]),
        owners=owners,
    )


def generation(source, owners=2):
    saved = source.checkpoint()
    return dict(
        width=5,
        owners=owners,
        expected_plan=saved.plan,
        expected_tick=saved.next_tick,
        expected_digest=saved.digest,
    )


@pytest.mark.parametrize(("owners", "size"), [(1, 134), (2, 146), (5, 182)])
def test_literal_frame_and_resume_at_second_drive(owners, size):
    source = runner(owners)
    source.advance()
    expected = generation(source, owners)
    saved = source.checkpoint()
    data = encode_partition(source)
    assert source.checkpoint() == saved
    order = b"L" if sys.byteorder == "little" else b"B"
    prefix = b"PREC\x01" + order + pack("<HHQ", 5, owners, 1)
    assert data == prefix + saved.plan + saved.digest + b"".join(saved.shards)
    assert len(data) == partition_frame_size(5, owners) == size == 10 + saved.payload_bytes
    target = runner(owners)
    restore_partition(target, data, **expected)
    assert target.checkpoint() == saved
    for tick in (2, 3, 4):
        source.advance()
        target.advance()
        assert target.next_tick == tick
        np.testing.assert_array_equal(target.state, source.state)
        assert encode_partition(source) == encode_partition(target)


def test_size_ceiling_without_allocating_a_tier():
    assert partition_frame_size(3000, 3000) == 60082
    for width, owners in ((0, 1), (3001, 1), (5, 0), (5, 6), (True, 1), (5, True)):
        with pytest.raises(ValueError):
            partition_frame_size(width, owners)


def refuses(target, data, expected):
    before = target.checkpoint()
    with pytest.raises(ValueError):
        restore_partition(target, data, **expected)
    assert target.checkpoint() == before


def test_reject_wrong_generation_or_configuration_and_recover_prior_frame():
    source = runner()
    expected = generation(source)
    prior = encode_partition(source)
    source.advance()
    current = encode_partition(source)
    target = runner()
    target.advance()
    target.advance()
    refuses(target, current, expected)
    refuses(target, current[:-1], generation(source))
    refuses(target, prior, generation(source))
    refuses(runner(weight=0.5), current, generation(source))
    refuses(runner(owners=1), current, generation(source))
    restore_partition(target, prior, **expected)
    assert target.next_tick == 0
    target.advance()
    assert target.checkpoint() == source.checkpoint()


def test_exact_immutable_input_and_independent_expectations():
    source = runner()
    source.advance()
    data = encode_partition(source)
    expected = generation(source)
    target = runner()
    for bad in (bytearray(data), memoryview(data), data[:-1], data + b"x", bytes(60083)):
        refuses(target, bad, expected)
    for change in (
        dict(width=8, owners=0),
        dict(width=2, owners=4),
        dict(expected_plan=bytes(32)),
        dict(expected_plan=expected["expected_plan"] + b"x"),
        dict(expected_digest=expected["expected_digest"] + b"x"),
        dict(expected_plan=bytearray(expected["expected_plan"])),
        dict(expected_digest=bytes(32)),
        dict(expected_digest=memoryview(expected["expected_digest"])),
        dict(expected_tick=True),
        dict(expected_tick=-1),
        dict(expected_tick=2**64),
    ):
        refuses(target, data, expected | change)


def test_corrupt_header_native_order_shard_or_mixed_generation():
    source = runner()
    old = encode_partition(source)
    source.advance()
    data = encode_partition(source)
    expected = generation(source)
    target = runner()
    for offset in (0, 4, 6, 8, 10, 18, 50, 82, 90, 94, 145):
        refuses(target, data[:offset] + bytes([data[offset] ^ 1]) + data[offset + 1 :], expected)
    foreign = b"B" if sys.byteorder == "little" else b"L"
    refuses(target, data[:5] + foreign + data[6:], expected)
    refuses(target, data[:110] + old[110:], expected)
    refuses(target, data[:82] + data[110:] + data[82:110], expected)


@pytest.mark.parametrize("fault", ["wrong_owner", "wrong_tick", "nan", "inf"])
def test_even_consistent_manifest_cannot_install_bad_last_shard(fault):
    source = runner()
    source.advance()
    data = encode_partition(source)
    expected = generation(source)
    if fault == "wrong_owner":
        body = data[82:118] + pack("<I", 0) + data[122:]
    elif fault == "wrong_tick":
        body = data[82:110] + pack("<Q", 0) + data[118:]
    else:
        body = data[82:-8] + pack("=d", float(fault))
    digest = sha256(data[18:50] + pack("<Q", 1) + body).digest()
    refuses(runner(), data[:50] + digest + body, expected | dict(expected_digest=digest))
