"""Bounded directed edge storage for state-to-state float64 projections."""

from typing import cast

import numpy as np
from numpy.typing import NDArray

from src.core.coupled_energy import Array

Index = NDArray[np.int64]
MAX_UNITS = 3000
MAX_EDGES = 4 * MAX_UNITS


def validate_recurrent_state(state: Array, width: int) -> None:
    if (
        type(state) is not np.ndarray
        or state.dtype != np.float64
        or state.shape != (width,)
        or not np.isfinite(state).all()
    ):
        raise ValueError("recurrent state requires one finite float64 value per unit")


class SparseRecurrence:
    """Project a state with one stored weight per directed edge.

    An edge from source i to destination j contributes state[i] * weight to
    the output at j. Accumulation follows the order of the supplied edges.
    """

    def __init__(self, width: int, sources: Index, destinations: Index, weights: Array) -> None:
        if type(width) is not int or not 1 <= width <= MAX_UNITS:
            raise ValueError("sparse recurrent width exceeds the supported tier")
        if (
            type(weights) is not np.ndarray
            or weights.dtype != np.float64
            or weights.ndim != 1
            or len(weights) > MAX_EDGES
            or not np.isfinite(weights).all()
        ):
            raise ValueError("sparse recurrence requires bounded finite float64 weights")
        for indexes in (sources, destinations):
            if (
                type(indexes) is not np.ndarray
                or indexes.dtype != np.int64
                or indexes.shape != weights.shape
                or np.any(indexes < 0)
                or np.any(indexes >= width)
            ):
                raise ValueError("sparse recurrence requires in-range directed edge indexes")
        if len(np.unique(sources * width + destinations)) != len(weights):
            raise ValueError("sparse recurrence cannot contain duplicate directed edges")
        self._width = width
        self._sources = sources.copy()
        self._destinations = destinations.copy()
        self._weights = weights.copy()
        for owned in (self._sources, self._destinations, self._weights):
            owned.setflags(write=False)

    @property
    def edges(self) -> int:
        return len(self._weights)

    @property
    def storage_bytes(self) -> int:
        return self._sources.nbytes + self._destinations.nbytes + self._weights.nbytes

    def project(self, state: Array) -> Array:
        validate_recurrent_state(state, self._width)
        if not self.edges:
            return np.zeros(self._width, dtype=np.float64)
        projected = np.bincount(
            self._destinations, weights=state[self._sources] * self._weights, minlength=self._width
        )
        if not np.isfinite(projected).all():
            raise ValueError("sparse recurrent projection exceeded finite float64")
        return cast(Array, projected)
