"""Design a matched topology control from caller-supplied NCP-shaped signed masks.

Rows are sources and columns are destinations. The caller identifies the four
command units explicitly. Returned snapshots describe wiring only. They cannot
attest package origin, parameter alignment, matched solver dynamics or performance.
No model construction, package wiring discovery or training happens here.
"""

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, permutations
from random import Random

import numpy as np

Mask = tuple[tuple[int, ...], ...]
Edge = tuple[int, int]


def _mask_digest(internal: Mask, sensory: Mask) -> str:
    # Fixed 12x12 then 3x12, row-major signed bytes independent of input dtype.
    return sha256(np.asarray(internal + sensory, dtype=np.int8).tobytes()).hexdigest()


@dataclass(frozen=True)
class NcpTopologyPair:
    """Immutable masks in the original node order with a shared sensory input."""

    original: Mask
    control: Mask
    sensory: Mask
    command_units: tuple[int, ...]
    seed: int
    changed_edges: tuple[Edge, ...]

    @property
    def original_sha256(self) -> str:
        return _mask_digest(self.original, self.sensory)

    @property
    def control_sha256(self) -> str:
        return _mask_digest(self.control, self.sensory)


def _snapshot(mask: np.ndarray, rows: int, name: str) -> Mask:
    if (
        type(mask) is not np.ndarray
        or mask.shape != (rows, 12)
        or mask.dtype.kind not in "iuf"
        or not np.all((mask == -1) | (mask == 0) | (mask == 1))
    ):
        raise ValueError(f"{name} must be a signed {rows}x12 mask containing only -1, 0, 1")
    return tuple(tuple(int(value) for value in row) for row in mask)


def build_ncp_topology_pair(
    internal: np.ndarray,
    sensory: np.ndarray,
    *,
    command_units: tuple[int, ...],
    seed: int,
) -> NcpTopologyPair:
    """Pick one signed degree-preserving switch, or fail if none is distinct.

    Example: build_ncp_topology_pair(internal, sensory, command_units=(1, 4, 7, 10), seed=0).
    Indices are illustrative. The seed selects among feasible switches only.
    """
    if (
        type(command_units) is not tuple
        or len(command_units) != 4
        or any(type(i) is not int or not 0 <= i < 12 for i in command_units)
        or len(set(command_units)) != 4
    ):
        raise ValueError("expected four distinct command indices in [0, 12)")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    units = tuple(sorted(command_units))
    original = _snapshot(internal, 12, "internal")
    inputs = _snapshot(sensory, 3, "sensory")
    # Why this: even moving signs among isomorphic supports would leave open
    # a pure relabeling explanation. Check all 4! joint row/column permutations.
    relabelings = {
        tuple(bool(original[i][j]) for i in order for j in order) for order in permutations(units)
    }
    edges = [(i, j) for i in units for j in units if i != j and original[i][j]]
    candidates: list[tuple[Edge, Edge]] = []
    for (a, b), (c, d) in combinations(edges, 2):
        if len({a, b, c, d}) != 4 or original[a][b] != original[c][d]:
            continue
        if original[a][d] or original[c][b]:
            continue
        # Each source and destination loses and gains one edge of the same sign.
        changed = {(a, b), (c, d), (a, d), (c, b)}
        support = tuple(bool(original[i][j]) ^ ((i, j) in changed) for i in units for j in units)
        if support not in relabelings:
            candidates.append(((a, b), (c, d)))
    if not candidates:
        raise ValueError("no distinct signed degree-preserving command switch exists")

    (a, b), (c, d) = Random(seed).choice(candidates)
    control = [list(row) for row in original]
    control[a][b] = control[c][d] = 0
    control[a][d] = control[c][b] = original[a][b]
    return NcpTopologyPair(
        original=original,
        control=tuple(tuple(row) for row in control),
        sensory=inputs,
        command_units=units,
        seed=seed,
        changed_edges=tuple(sorted(((a, b), (c, d), (a, d), (c, b)))),
    )
