"""Literal single-projection controls only. No runner, trajectory or model fitting."""

from collections import deque

import numpy as np
import pytest

from src.core.compact_destination_projection import CompactDestinationProjection
from src.core.sparse_recurrence import SparseRecurrence


@pytest.fixture
def reduction_widths(monkeypatch):
    """Predeclare and consume the exact reducer widths, including failed calls."""
    reduce = np.bincount
    widths: deque[int] = deque()

    def checked(destinations, *, weights, minlength):
        assert widths, "unexpected reduction"
        width = widths.popleft()
        assert minlength == width
        assert destinations.size and destinations.min() >= 0 and destinations.max() < width
        result = reduce(destinations, weights=weights, minlength=minlength)
        assert result.shape == (width,) and result.dtype == np.float64
        return result

    monkeypatch.setattr(np, "bincount", checked)
    yield widths
    assert not widths, "missing charged reduction"


def test_incoming_order_and_remote_sources_survive_uneven_and_empty_cuts(reduction_widths):
    # Row zero needs (1e16 - 1e16) + 1, which changes if sorted by source.
    sources = np.array([6, 4, 3, 1, 0, 2], dtype=np.int64)
    destinations = np.array([0, 4, 0, 0, 6, 4], dtype=np.int64)
    weights = np.array([1e16, -2.0, -1e16, 1.0, 0.5, 3.0])
    old = np.array([-2.0, 1.0, 2.0, 1.0, 0.5, -6.0, 1.0])
    expected = np.array([1.0, 0.0, 0.0, 0.0, 5.0, 0.0, -1.0])
    original = old.tobytes()
    serial = SparseRecurrence(7, sources, destinations, weights)
    reduction_widths.append(7)
    reference = serial.project(old)
    assert reference.tobytes() == expected.tobytes()
    for owners, occupied in ((1, (7,)), (3, (2, 3)), (7, (1, 1, 1))):
        s, d, w = sources.copy(), destinations.copy(), weights.copy()
        plan = CompactDestinationProjection(7, s, d, w, owners=owners)
        s.fill(0)
        d.fill(0)
        w.fill(0.0)
        reduction_widths.extend(occupied)
        result = plan.project(old)
        assert result.tobytes() == reference.tobytes()
        assert result.shape == (7,) and result.dtype == np.float64
        assert old.tobytes() == original and result.flags.owndata
        assert not np.shares_memory(old, result)
        assert not reduction_widths


def test_empty_graph_still_validates_unused_positions_without_calling_reducer(reduction_widths):
    empty = np.array([], dtype=np.int64)
    plan = CompactDestinationProjection(3, empty, empty, np.array([], dtype=np.float64), owners=3)
    assert plan.project(np.array([1.0, 2.0, 3.0])).tobytes() == bytes(24)
    with pytest.raises(ValueError, match="finite"):
        plan.project(np.array([0.0, np.nan, 1.0]))


def test_global_admission_before_local_indexing(reduction_widths):
    repeated = np.array([1, 1], dtype=np.int64)
    with pytest.raises(ValueError, match="duplicate"):
        CompactDestinationProjection(
            3, repeated, np.array([2, 2], dtype=np.int64), np.array([1.0, -1.0]), owners=3
        )
    with pytest.raises(ValueError, match="indexes"):
        CompactDestinationProjection(
            3, np.array([0.0]), np.array([2], dtype=np.int64), np.array([1.0]), owners=3
        )


def test_overflow_in_last_region_releases_no_partial_result_or_changed_plan(reduction_widths):
    plan = CompactDestinationProjection(
        3,
        np.array([0, 1], dtype=np.int64),
        np.array([0, 2], dtype=np.int64),
        np.array([1.0, 2.0]),
        owners=3,
    )
    too_large = np.array([4.0, np.finfo(np.float64).max, 0.0])
    before = too_large.tobytes()
    reduction_widths.extend((1, 1, 1, 1))
    with pytest.raises(ValueError, match="finite"):
        plan.project(too_large)
    assert too_large.tobytes() == before and len(reduction_widths) == 2
    complete = plan.project(np.array([4.0, 3.0, 0.0]))
    assert complete.tolist() == [4.0, 0.0, 6.0]
