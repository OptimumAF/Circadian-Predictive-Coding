"""Terminal guard boundaries over invented packet prefixes and a manual clock."""

from unittest.mock import Mock, call

import pytest

from guarded_cycle_fixtures import ORIGIN, make_guarded


@pytest.mark.parametrize(
    "fault, error",
    [
        ("raises", LookupError),
        ("reenter", RuntimeError),
        ("integer", ValueError),
        ("missing", ValueError),
        ("deadline", TimeoutError),
        ("cancel", RuntimeError),
        ("regress", ValueError),
    ],
)
def test_second_guard_failure_keeps_the_paid_prefix_and_consumes_the_owner(
    monkeypatch, fault, error
):
    lane = make_guarded(monkeypatch)
    observations = Mock(wraps=lane.observe)
    arrivals = Mock(wraps=lane.arrive)
    monkeypatch.setattr(lane, "observe", observations)
    monkeypatch.setattr(lane, "arrive", arrivals)
    entries: list[tuple[int, int]] = []

    def guard(number: int):
        assert number in (8, 16)
        work = lane.cycle.work
        assert work.terminal and work.completed == len(work.applied) == number
        assert work.admitted == lane.budget.updates_completed == number
        assert not lane.gate.snapshot().training_active
        assert work.timings[number - 1].first_poll_return_ns == lane.now
        assert work.timings[number].observation_wake_ns is None
        assert observations.call_count == arrivals.call_count == number
        guards = lane.cycle.guards
        assert guards.attempted == len(entries) + 1
        assert guards.returned == len(entries)
        assert guards.recommendation is None
        entries.append((number, lane.now))
        if number == 8:
            lane.now += 57
            return True

        if fault == "raises":
            raise LookupError("invented guard fault")
        if fault == "reenter":
            lane.run()
            pytest.fail("nested call renewed the owner")
        if fault == "integer":
            return 1
        if fault == "missing":
            return None
        if fault == "deadline":
            lane.now = ORIGIN + 311_000_000_000
        elif fault == "cancel":
            monkeypatch.setattr(lane, "cancelled", lambda: True)
        else:
            lane.now -= 1
        return False

    monkeypatch.setattr(lane, "guard", guard)
    with pytest.raises(error):
        lane.run()

    work, guards = lane.cycle.work, lane.cycle.guards
    assert [number for number, _ in entries] == [8, 16]
    assert guards.attempted == 2
    assert guards.returned == (1 if fault in ("raises", "reenter") else 2)
    unchecked = fault in ("deadline", "cancel", "regress")
    assert guards.verdicts == ((True, False) if unchecked else (True,))
    assert guards.checked_ns == (entries[0][1] + 57,)
    assert guards.recommendation is None
    assert work.decisions == 32 and work.deferrals == 0
    assert work.completed == work.admitted == len(work.applied) == 16
    assert work.restoration.charged == work.restoration.attempted == work.restoration.returned == 16
    assert work.sink_attempted == work.sink_returned == 16
    assert work.timings[16].observation_wake_ns is None

    with pytest.raises(RuntimeError):
        lane.run()
    assert (lane.cycle.work, lane.cycle.guards) == (work, guards)
    calls = [call(number) for number in range(1, 17)]
    assert observations.call_args_list == arrivals.call_args_list == calls
