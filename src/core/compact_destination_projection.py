"""Opt-in float64 projection with compact, sequential destination reductions.

Supply quiescent graph arrays during construction and one quiescent state per
call. Each call returns a new vector. There is no tick, activation or drive.
"""

import numpy as np

from src.core.coupled_energy import Array
from src.core.sparse_recurrence import Index, SparseRecurrence, validate_recurrent_state


class CompactDestinationProjection:
    """Reduce each owner's incoming links into its own contiguous output range."""

    def __init__(
        self, width: int, sources: Index, destinations: Index, weights: Array, *, owners: int
    ) -> None:
        # Global edge identity and caps apply before any local renumbering.
        SparseRecurrence(width, sources, destinations, weights)
        if type(owners) is not int or not 1 <= owners <= width:
            raise ValueError("owners must be a positive integer no greater than width")

        self._width = width
        # A stable sort preserves summation order even for interleaved destinations.
        order = np.argsort(destinations, kind="stable")
        self._sources = sources[order]
        self._destinations = destinations[order]
        self._weights = weights[order]

        cuts = [i * width // owners for i in range(owners + 1)]
        offsets = np.searchsorted(self._destinations, cuts).tolist()
        self._regions: list[tuple[slice, slice]] = []
        for owner in range(owners):
            if offsets[owner] == offsets[owner + 1]:
                continue
            links = slice(offsets[owner], offsets[owner + 1])
            self._destinations[links] -= cuts[owner]
            self._regions.append((slice(cuts[owner], cuts[owner + 1]), links))
        for owned in (self._sources, self._destinations, self._weights):
            owned.setflags(write=False)

    def project(self, state: Array) -> Array:
        """Validate once and expose the assembled projection only on finite success."""
        validate_recurrent_state(state, self._width)
        result = np.zeros(self._width, dtype=np.float64)
        # Match the serial finite-result refusal even when a product overflows.
        with np.errstate(over="ignore", invalid="ignore"):
            for region, links in self._regions:
                result[region] = np.bincount(
                    self._destinations[links],
                    weights=state[self._sources[links]] * self._weights[links],
                    minlength=region.stop - region.start,
                )
        if not np.isfinite(result).all():
            raise ValueError("compact destination projection exceeded finite float64")
        return result
