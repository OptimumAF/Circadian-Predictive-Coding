"""Nested receipt controls using literal ticks and the scripted phase port."""

from unittest.mock import Mock

import pytest

from src.app import continual_shift_benchmark as runner
from src.app.scheduled_sleep_timing import ScheduledSleepTiming, SleepInterval, SleepPhaseInterval
from test_scheduled_sleep_phases import PhaseHost
from test_scheduled_sleep_timing import apply


@pytest.fixture(autouse=True)
def _fixed_runner_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "perf_counter", lambda: 0.0)


@pytest.mark.parametrize("bad", [True, -1, 0.5, OSError("no sample")])
def test_invalid_phase_end_does_not_erase_other_receipts(bad: object) -> None:
    # The bool case would yield a plausible duration if silently cast to an int.
    clock = Mock(side_effect=[0, 0, 0, bad, 2, 5, 7, 9])
    timer = ScheduledSleepTiming(clock, profile_phases=True)
    host = PhaseHost(stages=("split", "prune"))
    assert apply(host, timer, guarded=False) == (3, 3, 4)
    assert clock.call_count == 8
    assert host.calls == ["core", "split", "prune"]
    (record,) = timer.attempts
    assert record.attempt == SleepInterval("attempt", 9, False)
    assert record.stages == (SleepInterval("core", 7, False),)
    assert record.phases == (
        SleepPhaseInterval("split", None, False),
        SleepPhaseInterval("prune", 3, False),
    )


@pytest.mark.parametrize(
    "ticks,split,prune,core",
    [
        ([1, 10, 9, 12, 13, 16, 17, 20], None, 3, 7),
        ([1, 10, 11, 14, 13, 16, 17, 20], 3, None, 7),
        ([1, 10, 9, 12, 11, 16, 15, 20], None, None, None),
    ],
)
def test_one_watermark_spans_core_and_phases(
    ticks: list[int], split: int | None, prune: int | None, core: int | None
) -> None:
    # A valid phase close advances the watermark even when its start was invalid.
    clock = Mock(side_effect=ticks)
    timer = ScheduledSleepTiming(clock, profile_phases=True)
    host = PhaseHost(stages=("split", "prune"))
    assert apply(host, timer, guarded=False) == (3, 3, 4)
    assert clock.call_count == 8
    (record,) = timer.attempts
    assert record.attempt == SleepInterval("attempt", 19, False)
    assert record.stages == (SleepInterval("core", core, False),)
    assert record.phases == (
        SleepPhaseInterval("split", split, False),
        SleepPhaseInterval("prune", prune, False),
    )


def test_bad_clock_during_failed_prune_preserves_error_and_restoration() -> None:
    clock = Mock(side_effect=[0, 1, 2, 3, 4, 5, 6, 7, 8, OSError("lost"), 10, 11, 12, 13])
    timer = ScheduledSleepTiming(clock, profile_phases=True)
    host = PhaseHost(failure="prune")
    with pytest.raises(RuntimeError, match="scripted prune"):
        apply(host, timer)
    assert clock.call_count == 14
    assert host.value == 0
    assert host.calls == ["snapshot", "guard_pre", "core", "split", "prune", "restore"]
    (record,) = timer.attempts
    assert record.attempt == SleepInterval("attempt", 13, True)
    assert record.stages == (
        SleepInterval("snapshot", 1, False),
        SleepInterval("guard_pre", 1, False),
        SleepInterval("core", 5, True),
        SleepInterval("restore", 1, False),
    )
    assert record.phases == (
        SleepPhaseInterval("split", 1, False),
        SleepPhaseInterval("prune", None, True),
    )


@pytest.mark.parametrize("failure,reads", [("core", 10), ("guard_post", 16)])
def test_runner_failure_keeps_only_phases_actually_reached(failure: str, reads: int) -> None:
    clock = Mock(side_effect=range(reads))
    timer = ScheduledSleepTiming(clock, profile_phases=True)
    host = PhaseHost(stages=("split", "prune"), failure=failure)
    with pytest.raises(RuntimeError, match=f"scripted {failure}"):
        apply(host, timer)
    assert clock.call_count == reads
    assert host.value == 0 and host.calls[-1] == "restore"
    (record,) = timer.attempts
    assert record.attempt.raised
    assert [s.stage for s in record.stages if s.raised] == [failure]
    if failure == "core":
        assert record.phases == ()
    else:
        assert record.phases == (
            SleepPhaseInterval("split", 1, False),
            SleepPhaseInterval("prune", 1, False),
        )
