"""Scalar wake observer contracts with synthetic boundaries and no learner."""

from unittest.mock import Mock

import pytest

from src.core.wake_phase_timing import WakePhaseTiming


def test_a_claim_consumes_even_an_empty_attempt_without_sampling():
    clock = Mock()
    timer = WakePhaseTiming(clock)
    timer._claim()
    timer._finish(raised=True)
    with pytest.raises(ValueError, match="fresh"):
        timer._claim()
    assert timer.snapshot() == []
    clock.assert_not_called()


def test_transitions_share_one_tick_and_snapshots_publish_only_closed_rows():
    start = 2**80
    clock = Mock(side_effect=[start, start, start + 3, start + 14])
    timer = WakePhaseTiming(clock)
    timer._claim()
    timer._start("relaxation")
    assert clock.call_count == 1 and timer.snapshot() == []
    timer._start("update")
    first = timer.snapshot()
    assert clock.call_count == 2
    assert first == [{"stage": "relaxation", "elapsed_ns": 0, "raised": False}]
    timer._start("bookkeeping")
    assert clock.call_count == 3 and len(timer.snapshot()) == 2
    timer._finish(raised=False)
    expected = [
        {"stage": "relaxation", "elapsed_ns": 0, "raised": False},
        {"stage": "update", "elapsed_ns": 3, "raised": False},
        {"stage": "bookkeeping", "elapsed_ns": 11, "raised": False},
    ]
    assert first == expected[:1]
    rows = timer.snapshot()
    assert rows == expected
    rows[0]["raised"] = True
    rows.clear()
    timer._finish(raised=True)
    with pytest.raises(ValueError, match="fresh"):
        timer._claim()
    assert timer.snapshot() == expected and clock.call_count == 4


class IntSubclass(int):
    pass


@pytest.mark.parametrize("bad", [True, False, 1.0, IntSubclass(2), -1, None, OSError("gap")])
def test_invalid_shared_boundary_loses_both_adjacent_durations_and_recovers(bad):
    clock = Mock(side_effect=[0, bad, 4, 8])
    timer = WakePhaseTiming(clock)
    timer._claim()
    timer._start("relaxation")
    timer._start("update")
    timer._start("bookkeeping")
    timer._finish(raised=False)
    assert timer.snapshot() == [
        {"stage": "relaxation", "elapsed_ns": None, "raised": False},
        {"stage": "update", "elapsed_ns": None, "raised": False},
        {"stage": "bookkeeping", "elapsed_ns": 4, "raised": False},
    ]
    assert clock.call_count == 4


def test_a_regression_cannot_lower_the_floor_for_the_next_boundary():
    clock = Mock(side_effect=[10, 8, 9, 14])
    timer = WakePhaseTiming(clock)
    timer._claim()
    timer._start("relaxation")
    timer._start("update")
    timer._start("bookkeeping")
    timer._finish(raised=False)
    assert [row["elapsed_ns"] for row in timer.snapshot()] == [None, None, None]
    assert clock.call_count == 4


@pytest.mark.parametrize("length", [1, 2, 3])
def test_only_the_final_reached_stage_is_marked_raised(length):
    clock = Mock(side_effect=[1, 3, 6, 10])
    timer = WakePhaseTiming(clock)
    timer._claim()
    timer._start("relaxation")
    if length >= 2:
        timer._start("update")
    if length == 3:
        timer._start("bookkeeping")
    timer._finish(raised=True)
    assert clock.call_count == length + 1
    labels = ("relaxation", "update", "bookkeeping")[:length]
    assert timer.snapshot() == [
        {"stage": label, "elapsed_ns": i + 2, "raised": i == length - 1}
        for i, label in enumerate(labels)
    ]


@pytest.mark.parametrize("ticks", [(OSError("start"), 5), (5, OSError("end"))])
def test_missing_outer_boundary_does_not_erase_a_failure(ticks):
    clock = Mock(side_effect=ticks)
    timer = WakePhaseTiming(clock)
    timer._claim()
    timer._start("relaxation")
    timer._finish(raised=True)
    assert timer.snapshot() == [{"stage": "relaxation", "elapsed_ns": None, "raised": True}]
    assert clock.call_count == 2
