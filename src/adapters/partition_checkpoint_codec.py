"""Bounded native-state envelope for serial partition restarts, with no file access."""

from struct import Struct
import sys

from src.core.partitioned_recurrence import PartitionCheckpoint, PartitionedRecurrence
from src.core.sparse_recurrence import MAX_UNITS

_HEADER = Struct("<4sBcHHQ32s32s")
_NATIVE = b"L" if sys.byteorder == "little" else b"B"


def partition_frame_size(width: int, owners: int) -> int:
    """Exact byte length including one uint64 tick and uint32 ID per shard."""
    if type(width) is not int or not 1 <= width <= MAX_UNITS:
        raise ValueError("unsupported partition width")
    if type(owners) is not int or not 1 <= owners <= width:
        raise ValueError("invalid owner count")
    return _HEADER.size + 12 * owners + 8 * width


def _header(width: int, owners: int, plan: bytes, tick: int, digest: bytes) -> bytes:
    # Fixed-width struct fields would silently truncate or pad a malformed binding.
    if (
        type(plan) is not bytes
        or len(plan) != 32
        or type(digest) is not bytes
        or len(digest) != 32
        or type(tick) is not int
        or not 0 <= tick < 2**64
    ):
        raise ValueError("invalid partition generation binding")
    return _HEADER.pack(b"PREC", 1, _NATIVE, width, owners, tick, plan, digest)


def encode_partition(runner: PartitionedRecurrence) -> bytes:
    """Capture a fresh generation from the bounded local runner in native order."""
    if type(runner) is not PartitionedRecurrence:
        raise ValueError("expected a partitioned recurrence")
    saved = runner.checkpoint()
    owners = len(saved.shards)
    width = sum(len(shard) - 12 for shard in saved.shards) // 8
    size = partition_frame_size(width, owners)
    header = _header(width, owners, saved.plan, saved.next_tick, saved.digest)
    if len(header) + sum(map(len, saved.shards)) != size:
        raise ValueError("inconsistent partition state size")
    return b"".join((header, *saved.shards))


def restore_partition(
    runner: PartitionedRecurrence,
    data: bytes,
    *,
    width: int,
    owners: int,
    expected_plan: bytes,
    expected_tick: int,
    expected_digest: bytes,
) -> None:
    """Install only the exact generation selected independently by the caller."""
    size = partition_frame_size(width, owners)
    if type(runner) is not PartitionedRecurrence or type(data) is not bytes or len(data) != size:
        raise ValueError("expected a partitioned recurrence and one exact byte frame")
    # No length, counter or allocation is driven by an input header.
    header = _header(width, owners, expected_plan, expected_tick, expected_digest)
    if data[: _HEADER.size] != header:
        raise ValueError("partition format, order, layout or generation mismatch")

    def offset(owner: int) -> int:
        return _HEADER.size + 12 * owner + 8 * (owner * width // owners)

    shards = tuple(data[offset(i) : offset(i + 1)] for i in range(owners))
    # Core validates the local plan, shard prefixes, manifest and every state value
    # before the single state/tick install. Nothing fallible follows that commit.
    runner.restore(PartitionCheckpoint(expected_plan, expected_tick, shards, expected_digest))
