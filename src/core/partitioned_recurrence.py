"""Serial destination partitions for the bounded float64 sparse projection.

The caller owns generation selection and the matching graph and drive cycle.
Checkpoints are immutable in-process records. There is no disk or transport layer.
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from struct import pack

import numpy as np

from src.core.compact_destination_projection import CompactDestinationProjection
from src.core.coupled_energy import Array
from src.core.sparse_recurrence import Index, SparseRecurrence, validate_recurrent_state

_PROTOCOL = b"partitioned-sparse-tanh-f64-v1"
_MAX_TICK = 2**64 - 1
_MAX_DRIVES = 8


@dataclass(frozen=True)
class PartitionCheckpoint:
    """One committed state split by destination, with a common manifest."""

    plan: bytes
    next_tick: int
    shards: tuple[bytes, ...]
    digest: bytes

    @property
    def payload_bytes(self) -> int:
        """Count logical fields including owner/tick headers and two digests."""
        return 8 + len(self.plan) + len(self.digest) + sum(map(len, self.shards))


def _manifest(plan: bytes, tick: int, shards: tuple[bytes, ...]) -> bytes:
    stamp = sha256(plan + pack("<Q", tick))
    for shard in shards:
        stamp.update(shard)
    return stamp.digest()


class PartitionedRecurrence:
    """Update all owners from one prior vector, committing only complete ticks.

    Calls are single-threaded. Inputs must remain quiescent during construction.
    Full owners project at global width. Compact owners reduce into their own ranges.
    """

    def __init__(
        self,
        width: int,
        sources: Index,
        destinations: Index,
        weights: Array,
        drives: Array,
        initial: Array,
        *,
        owners: int,
        backend: str = "full",
    ) -> None:
        if type(backend) is not str or backend not in ("full", "compact"):
            raise ValueError("partition backend must be full or compact")
        # Each path validates the whole graph before splitting or renumbering edges.
        self._compact: CompactDestinationProjection | None = None
        if backend == "compact":
            self._compact = CompactDestinationProjection(
                width, sources, destinations, weights, owners=owners
            )
        else:
            SparseRecurrence(width, sources, destinations, weights)
        validate_recurrent_state(initial, width)
        if type(owners) is not int or not 1 <= owners <= width:
            raise ValueError("owners must be a positive integer no greater than width")
        if (
            type(drives) is not np.ndarray
            or drives.dtype != np.float64
            or drives.ndim != 2
            or not 1 <= len(drives) <= _MAX_DRIVES
            or drives.shape[1] != width
            or not np.isfinite(drives).all()
        ):
            raise ValueError("requires one to eight finite float64 drive rows of matching width")
        self._drives = drives.copy()
        self._drives.setflags(write=False)
        self._state = initial.copy()
        self._tick = 0
        self._width = width
        self._ranges = tuple(
            slice(i * width // owners, (i + 1) * width // owners) for i in range(owners)
        )
        boundaries = [part.stop for part in self._ranges]
        targets = np.searchsorted(boundaries, destinations, side="right")
        origins = np.searchsorted(boundaries, sources, side="right")
        self._remote_edges = int(np.count_nonzero(targets != origins))
        # Both layouts retain exactly one int64 pair and one float64 weight per edge.
        self._graph_bytes = sources.nbytes + destinations.nbytes + weights.nbytes
        self._parts: tuple[SparseRecurrence, ...] = ()
        if self._compact is None:
            self._parts = tuple(
                SparseRecurrence(width, sources[mask], destinations[mask], weights[mask])
                for mask in (targets == i for i in range(owners))
            )
            self._owner_edge_counts = tuple(part.edges for part in self._parts)
        else:
            counts = Counter(targets.tolist())
            self._owner_edge_counts = tuple(counts[i] for i in range(owners))

        # The protocol binds original edge order and owner cuts, independent of layout.
        binding = sha256(_PROTOCOL + pack("<IIII", width, owners, len(weights), len(drives)))
        for array in (sources, destinations, weights, self._drives, self._state):
            binding.update(array.tobytes())
        self._plan = binding.digest()

    @property
    def next_tick(self) -> int:
        return self._tick

    @property
    def state(self) -> Array:
        return self._state.copy()

    @property
    def remote_edges(self) -> int:
        """Logical source values crossing owner boundaries once per tick."""
        return self._remote_edges

    @property
    def graph_bytes(self) -> int:
        return self._graph_bytes

    @property
    def backend(self) -> str:
        return "compact" if self._compact is not None else "full"

    @property
    def owner_edge_counts(self) -> tuple[int, ...]:
        """Number of incoming edges in destination-owner order."""
        return self._owner_edge_counts

    @property
    def owner_output_widths(self) -> tuple[int, ...]:
        """Logical output slots per owner, excluding the compact assembly vector."""
        if self._compact is None:
            return (self._width,) * len(self._ranges)
        return tuple(
            region.stop - region.start if edges else 0
            for region, edges in zip(self._ranges, self._owner_edge_counts, strict=True)
        )

    def advance(self) -> None:
        """Advance one complete synchronous tanh tick or preserve all live state."""
        if self._tick == _MAX_TICK:
            raise ValueError("the next tick would overflow uint64")
        drive = self._drives[self._tick % len(self._drives)]
        with np.errstate(over="raise", invalid="raise"):
            if self._compact is None:
                successor = np.empty_like(self._state)
                for region, part in zip(self._ranges, self._parts, strict=True):
                    local = part.project(self._state)[region]
                    successor[region] = np.tanh(local + drive[region])
            else:
                # The detached projection can become the successor once all reads finish.
                successor = self._compact.project(self._state)
                for region in self._ranges:
                    successor[region] = np.tanh(successor[region] + drive[region])
        validate_recurrent_state(successor, self._width)
        self._state, self._tick = successor, self._tick + 1

    def checkpoint(self) -> PartitionCheckpoint:
        """Return an immutable generation. A caller may keep a prior one for fallback."""
        shards = tuple(
            pack("<QI", self._tick, owner) + self._state[region].tobytes()
            for owner, region in enumerate(self._ranges)
        )
        return PartitionCheckpoint(
            self._plan, self._tick, shards, _manifest(self._plan, self._tick, shards)
        )

    def restore(self, checkpoint: PartitionCheckpoint) -> None:
        """Verify a complete local generation before installing state and drive phase."""
        if type(checkpoint) is not PartitionCheckpoint:
            raise ValueError("expected a partition checkpoint")
        tick = checkpoint.next_tick
        shards = checkpoint.shards
        if (
            type(tick) is not int
            or not 0 <= tick <= _MAX_TICK
            or type(checkpoint.plan) is not bytes
            or checkpoint.plan != self._plan
            or type(shards) is not tuple
            or len(shards) != len(self._ranges)
            or type(checkpoint.digest) is not bytes
            or len(checkpoint.digest) != 32
        ):
            raise ValueError("incompatible checkpoint plan, tick or manifest")
        for owner, (region, shard) in enumerate(zip(self._ranges, shards, strict=True)):
            if (
                type(shard) is not bytes
                or len(shard) != 12 + 8 * (region.stop - region.start)
                or shard[:12] != pack("<QI", tick, owner)
            ):
                raise ValueError("incomplete or inconsistent partition shard")
        if _manifest(self._plan, tick, shards) != checkpoint.digest:
            raise ValueError("checkpoint content changed")
        state = np.empty_like(self._state)
        for region, shard in zip(self._ranges, shards, strict=True):
            state[region] = np.frombuffer(shard, dtype=np.float64, offset=12)
        validate_recurrent_state(state, self._width)
        self._state, self._tick = state, tick
