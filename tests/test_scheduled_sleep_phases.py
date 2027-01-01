"""Nested scheduled sleep on the existing integer-only host, with invented clock ticks."""

from dataclasses import FrozenInstanceError
from inspect import Parameter, signature
from typing import Any, Literal
from unittest.mock import Mock

import pytest

from src.app import continual_shift_benchmark as runner
from src.app.scheduled_sleep_timing import (
    ScheduledSleepTiming,
    SleepAttemptTiming,
    SleepInterval,
    SleepPhaseInterval,
)
from src.core.sleep_clocks import SleepEpochProgress
from src.core.sleep_phase_timing import SleepPhaseTiming
from src.core.sleep_telemetry import SleepEventTelemetry
from test_scheduled_sleep_timing import ScriptedModel, apply


Phase = Literal["split", "prune", "homeostasis", "replay"]
PHASES: tuple[Phase, ...] = ("split", "prune", "homeostasis", "replay")


class PhaseHost(ScriptedModel):
    """Keep the existing transaction script and add only inert nested visits."""

    def __init__(self, *, after=0.9, failure=None, stages=PHASES):
        super().__init__(after=after, failure=failure)
        self.stages = stages
        self.forwarded: list[dict[str, Any]] = []

    def sleep_event(self, **kwargs):
        self.forwarded.append(kwargs)
        timer = kwargs.get("phase_timing")
        if timer is not None:
            assert type(timer) is SleepPhaseTiming
            timer._claim()
        return super().sleep_event(**kwargs)

    def visit(self, stage):
        super().visit(stage)
        if stage == "core":
            timer = self.forwarded[-1].get("phase_timing")
            for name in self.stages:
                visit = super().visit
                if timer is not None:
                    visit = timer._wrap(name, visit)
                visit(name)


@pytest.fixture(autouse=True)
def fixed_runner_clock(monkeypatch):
    # The original runner also reads its own clock for the event envelope.
    monkeypatch.setattr(runner, "perf_counter", lambda: 0.0)


def accepted_stages():
    return (
        SleepInterval("snapshot", 1, False),
        SleepInterval("guard_pre", 1, False),
        SleepInterval("core", 9, False),
        SleepInterval("guard_post", 1, False),
    )


def completed_phases():
    return tuple(SleepPhaseInterval(stage, 1, False) for stage in PHASES)


def test_enabled_adds_only_the_native_timer_and_leaves_default_and_emitted_events_intact():
    host = PhaseHost()

    def run(observer):
        host.value = 0
        host.calls.clear()
        events: list[SleepEventTelemetry] = []
        decisions = []
        counts = apply(
            host, observer, sink=events.append, decision=lambda *args: decisions.append(args)
        )
        return counts, list(host.calls), host.value, decisions, events

    plain = run(None)
    default_clock = Mock(side_effect=range(10))
    default = ScheduledSleepTiming(default_clock)
    assert run(default) == plain
    active_clock = Mock(side_effect=range(18))
    active = ScheduledSleepTiming(active_clock, profile_phases=True)
    assert run(active) == plain
    counts, calls, value, decisions, events = plain
    assert counts == (3, 3, 4) and value == 1
    assert calls == ["snapshot", "guard_pre", "core", *PHASES, "guard_post"]
    assert decisions == [(1, 0.8, 0.9, True, True)] and events[0].outcome == "accepted"

    expected = dict(
        adaptation_policy=None, force_sleep=True, epoch_progress=SleepEpochProgress(3, 4)
    )
    ordinary, omitted, enabled = host.forwarded
    assert ordinary == omitted == expected
    timer = enabled["phase_timing"]
    assert enabled == {**expected, "phase_timing": timer} and type(timer) is SleepPhaseTiming
    assert default_clock.call_count == 10 and active_clock.call_count == 18
    (legacy,) = default.attempts
    assert legacy.phases == () and legacy.attempt == SleepInterval("attempt", 9, False)
    assert legacy == SleepAttemptTiming(3, legacy.attempt, legacy.stages)
    assert legacy.stages[2] == SleepInterval("core", 1, False)
    assert active.attempts == (
        SleepAttemptTiming(
            3, SleepInterval("attempt", 17, False), accepted_stages(), completed_phases()
        ),
    )


def test_missed_schedule_leaves_no_timer_argument_or_receipt():
    clock = Mock(side_effect=AssertionError("a miss read the observer clock"))
    timing = ScheduledSleepTiming(clock, profile_phases=True)
    host = PhaseHost()
    events: list[SleepEventTelemetry] = []
    assert apply(host, timing, interval=2, sink=events.append) == (2, 3, 4)
    assert [event.outcome for event in events] == ["skipped"]
    assert host.forwarded == host.calls == [] and timing.attempts == ()
    clock.assert_not_called()


@pytest.mark.parametrize("stages", [(), ("replay",)])
def test_unguarded_core_contains_only_reached_work(stages):
    ticks = [1, 5, 8, 13, 20, 31] if stages else [1, 5, 20, 31]
    clock = Mock(side_effect=ticks)
    timing = ScheduledSleepTiming(clock, profile_phases=True)
    host = PhaseHost(stages=stages)
    events: list[SleepEventTelemetry] = []
    assert apply(host, timing, guarded=False, sink=events.append) == (3, 3, 4)
    assert host.calls == ["core", *stages] and host.value == 1
    assert events[0].outcome == "applied" and clock.call_count == len(ticks)
    (receipt,) = timing.attempts
    assert receipt.attempt == SleepInterval("attempt", 30, False)
    assert receipt.stages == (SleepInterval("core", 15, False),)
    assert receipt.phases == ((SleepPhaseInterval("replay", 5, False),) if stages else ())


def test_guard_rejection_restores_the_host_but_keeps_all_completed_phase_receipts():
    clock = Mock(side_effect=range(20))
    timing = ScheduledSleepTiming(clock, profile_phases=True)
    host = PhaseHost(after=0.6)
    events: list[SleepEventTelemetry] = []
    decisions = []
    counts = runner._run_sleep_with_error_retries(
        lambda sink: apply(host, timing, sink=sink, decision=lambda *args: decisions.append(args)),
        events.append,
        1,
    )
    assert counts == (2, 3, 4) and host.value == 0 and clock.call_count == 20
    assert host.calls == ["snapshot", "guard_pre", "core", *PHASES, "guard_post", "restore"]
    assert decisions == [(1, 0.8, 0.6, True, False)]
    (event,) = events
    assert event.outcome == "rolled_back" and event.replay.applied_updates == 0
    (receipt,) = timing.attempts
    assert receipt.attempt == SleepInterval("attempt", 19, False)
    assert receipt.stages == (*accepted_stages(), SleepInterval("restore", 1, False))
    assert receipt.phases == completed_phases()
    with pytest.raises(FrozenInstanceError):
        setattr(receipt.phases[0], "raised", True)
    assert timing.attempts[0].phases == completed_phases()


def test_restored_retry_keeps_the_failed_prefix_and_claims_a_fresh_timer():
    # The failed core reaches split and prune. Restart the clock lower for the retry.
    clock = Mock(side_effect=[*range(14), *range(18)])
    timing = ScheduledSleepTiming(clock, profile_phases=True)
    host = PhaseHost(failure="prune")
    events: list[SleepEventTelemetry] = []
    counts = runner._run_sleep_with_error_retries(
        lambda sink: apply(host, timing, sink=sink), events.append, 1
    )
    assert counts == (3, 3, 4) and host.value == 1 and clock.call_count == 32
    assert [event.outcome for event in events] == ["error", "accepted"]
    assert host.calls == [
        "snapshot",
        "guard_pre",
        "core",
        "split",
        "prune",
        "restore",
        "snapshot",
        "guard_pre",
        "core",
        *PHASES,
        "guard_post",
    ]
    first, second = timing.attempts
    assert first.global_epoch == second.global_epoch == 3
    assert first.attempt == SleepInterval("attempt", 13, True)
    assert first.stages == (
        SleepInterval("snapshot", 1, False),
        SleepInterval("guard_pre", 1, False),
        SleepInterval("core", 5, True),
        SleepInterval("restore", 1, False),
    )
    assert first.phases == (
        SleepPhaseInterval("split", 1, False),
        SleepPhaseInterval("prune", 1, True),
    )
    assert second.attempt == SleepInterval("attempt", 17, False)
    assert second.stages == accepted_stages() and second.phases == completed_phases()
    old, new = (call["phase_timing"] for call in host.forwarded)
    assert old is not new
    assert len(old.snapshot()) == 2 and len(new.snapshot()) == 4


@pytest.mark.parametrize("profile", [1, None, "false"])
def test_implicit_truthiness_cannot_enable_phase_observation(profile):
    clock = Mock()
    with pytest.raises(TypeError, match="profile_phases"):
        ScheduledSleepTiming(clock, profile_phases=profile)
    clock.assert_not_called()


def test_the_opt_in_flag_must_be_named():
    flag = signature(ScheduledSleepTiming).parameters["profile_phases"]
    assert flag.kind is Parameter.KEYWORD_ONLY and flag.default is False
