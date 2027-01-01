"""Scripted sleep transactions with a deterministic clock and no training."""

from collections.abc import Callable
from itertools import count
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.app import continual_shift_benchmark as runner
from src.app import scheduled_sleep_timing
from src.app.scheduled_sleep_timing import ScheduledSleepTiming, SleepInterval
from src.core.circadian_predictive_coding import SleepEventResult
from src.core.sleep_telemetry import (
    ChemicalSummaries,
    ChemicalSummary,
    SleepBudgets,
    SleepDurations,
    SleepEventTelemetry,
    SleepReplayUsage,
    SleepStructuralChanges,
)
from src.infra.datasets import LabeledData


class ScriptedModel:
    """Mutate one integer so rejection and restoration are visible."""

    def __init__(self, *, after=0.9, failure=None):
        self.config = SimpleNamespace(sleep_mode="components")
        self.hidden_dim = 1
        self.value = 0
        self.after = after
        self.failure = failure
        self.calls: list[str] = []

    def should_trigger_sleep(self):
        return False

    def visit(self, stage):
        self.calls.append(stage)
        if self.failure == stage:
            self.failure = None
            raise RuntimeError(f"scripted {stage}")

    def snapshot_state(self):
        self.visit("snapshot")
        return self.value

    def restore_state(self, saved):
        self.visit("restore")
        self.value = saved

    def compute_accuracy(self, inputs, targets):
        self.visit("guard_post" if self.value else "guard_pre")
        return self.after if self.value else 0.8

    def get_sleep_chemical_summaries(self):
        summary = ChemicalSummary(1, 0.0, 0.0, 0.0)
        return ChemicalSummaries(summary, summary, summary)

    def get_sleep_clocks(self):
        return SimpleNamespace(wake_batches=1)

    def sleep_event(self, **kwargs):
        self.value += 1
        self.visit("core")
        chemistry = self.get_sleep_chemical_summaries()
        event = SleepEventTelemetry(
            format_version=1,
            trigger_reason="forced",
            outcome="applied",
            reason="scripted",
            completed_epoch=3,
            wake_batches=1,
            budgets=SleepBudgets(0, 0, 1, None),
            changes=SleepStructuralChanges((), (), (), (), (), (), ()),
            before_width=1,
            proposed_width=1,
            final_width=1,
            guard=None,
            replay=SleepReplayUsage(2, 1, 2, 1),
            chemistry_before=chemistry,
            chemistry_proposed=chemistry,
            chemistry_final=chemistry,
            durations=SleepDurations(0.0, 0.0),
        )
        return SleepEventResult(1, 1, (), (), performed=True, telemetry=event)


def apply(model: Any, timing=None, *, guarded=True, interval=1, sink=None, decision=None):
    call = runner._apply_scheduled_sleep if timing is None else timing.apply
    return call(
        model=model,
        sleep_interval=interval,
        epoch_index=1,
        global_epoch=3,
        total_epochs=4,
        force_sleep=True,
        sleep_event_count=2,
        total_splits=3,
        total_prunes=4,
        guard=LabeledData(np.zeros((1, 1)), np.ones((1, 1))) if guarded else None,
        guard_role_hash="a" * 64 if guarded else None,
        on_guard_decision=decision,
        on_sleep_event=sink,
    )


def ticks():
    return ScheduledSleepTiming(count(0, 7).__next__)


@pytest.mark.parametrize(
    "guarded,after,outcome",
    [(False, 0.9, "applied"), (True, 0.9, "accepted"), (True, 0.6, "rolled_back")],
)
def test_observation_preserves_decision_and_separates_nested_work(
    guarded, after, outcome, monkeypatch
):
    monkeypatch.setattr(runner, "perf_counter", lambda: 10.0)
    timing = ticks()

    def run(observer):
        model = ScriptedModel(after=after)
        decisions = []
        events: list[SleepEventTelemetry] = []
        counts = apply(
            model,
            observer,
            guarded=guarded,
            sink=events.append,
            decision=lambda *args: decisions.append(args),
        )
        return counts, model.value, model.calls, decisions, events

    ordinary = run(None)
    assert run(timing) == ordinary
    counts, value, calls, decisions, events = ordinary
    retained = int(outcome != "rolled_back")
    assert counts == (2 + retained, 3, 4) and value == retained
    assert decisions == ([(1, 0.8, after, True, bool(retained))] if guarded else [])
    assert len(events) == 1 and events[0].outcome == outcome
    assert events[0].replay.applied_updates == retained
    expected = ["snapshot", "guard_pre", "core", "guard_post"] if guarded else ["core"]
    if not retained:
        expected.append("restore")
    assert calls == expected
    (record,) = timing.attempts
    assert record.global_epoch == 3
    assert record.attempt == SleepInterval("attempt", 7 * (2 * len(calls) + 1), False)
    assert record.stages == tuple(SleepInterval(name, 7, False) for name in calls)


def test_disabled_observation_and_missed_schedule_do_not_read_the_clock(monkeypatch):
    observed: list[bool] = []
    with monkeypatch.context() as ordinary:
        ordinary.setattr(
            scheduled_sleep_timing._ObservedModel, "_tick", lambda _: observed.append(True)
        )
        assert apply(ScriptedModel()) == (3, 3, 4)
        assert observed == []
    clock_reads: list[int] = []

    def tick():
        clock_reads.append(1)
        return 0

    timing = ScheduledSleepTiming(tick)
    events: list[SleepEventTelemetry] = []
    model = ScriptedModel()
    assert apply(model, timing, interval=2, sink=events.append) == (2, 3, 4)
    assert events[0].outcome == "skipped"
    assert model.calls == clock_reads == []
    assert timing.attempts == ()


@pytest.mark.parametrize("failure", ["snapshot", "guard_pre", "core", "guard_post", "restore"])
def test_first_failure_keeps_completed_work_and_original_restore_behavior(failure):
    model = ScriptedModel(after=0.1, failure=failure)
    timing = ticks()
    events: list[SleepEventTelemetry] = []
    with pytest.raises(RuntimeError, match=f"scripted {failure}"):
        apply(model, timing, sink=events.append)
    (record,) = timing.attempts
    assert record.attempt.raised
    assert [s.stage for s in record.stages] == model.calls
    assert [s.stage for s in record.stages if s.raised] == [failure]
    assert all(s.elapsed_ns == 7 for s in record.stages)
    if failure in ("snapshot", "restore"):
        assert events == []
    else:
        assert events[0].outcome == "error"
        assert model.calls[-1] == "restore" and model.value == 0


@pytest.mark.parametrize("after", [float("nan"), float("inf")])
def test_nonfinite_score_is_a_returned_score_and_a_failed_attempt(after):
    model = ScriptedModel(after=after)
    timing = ticks()
    events: list[SleepEventTelemetry] = []
    with pytest.raises(ValueError, match="finite after sleep"):
        apply(model, timing, sink=events.append)
    (record,) = timing.attempts
    assert record.attempt.raised
    assert record.stages[-2:] == (
        SleepInterval("guard_post", 7, False),
        SleepInterval("restore", 7, False),
    )
    assert model.value == 0 and events[0].reason == "inner_guard_post_nonfinite"


def test_restored_retry_retains_both_attempts_and_one_applied_event():
    model = ScriptedModel(failure="core")
    timing = ticks()
    events: list[SleepEventTelemetry] = []
    counts = runner._run_sleep_with_error_retries(
        lambda sink: apply(model, timing, sink=sink), events.append, 1
    )
    assert counts == (3, 3, 4) and model.value == 1
    first, second = timing.attempts
    assert first.global_epoch == second.global_epoch == 3
    assert first.attempt.raised and not second.attempt.raised
    assert [s.stage for s in first.stages] == ["snapshot", "guard_pre", "core", "restore"]
    assert [s.stage for s in second.stages] == ["snapshot", "guard_pre", "core", "guard_post"]
    assert [e.outcome for e in events] == ["error", "accepted"]


def test_observer_close_failure_cannot_start_retry_after_commit():
    ticks = count()

    def clock():
        tick = next(ticks)
        if tick == 9:
            raise RuntimeError("attempt end unavailable")
        return tick

    model = ScriptedModel()
    timing = ScheduledSleepTiming(clock)
    events: list[SleepEventTelemetry] = []
    result = runner._run_sleep_with_error_retries(
        lambda sink: apply(model, timing, sink=sink), events.append, 1
    )
    assert result == (3, 3, 4) and model.value == 1
    assert [event.outcome for event in events] == ["accepted"]
    (record,) = timing.attempts
    assert record.attempt == SleepInterval("attempt", None, False)
    assert all(stage.elapsed_ns == 1 for stage in record.stages)


def test_unguarded_core_failure_performs_no_extra_restore_or_retry():
    model = ScriptedModel(failure="core")
    timing = ticks()
    events: list[SleepEventTelemetry] = []
    with pytest.raises(RuntimeError, match="scripted core"):
        runner._run_sleep_with_error_retries(
            lambda sink: apply(model, timing, guarded=False, sink=sink), events.append, 1
        )
    assert events == [] and model.calls == ["core"]
    (record,) = timing.attempts
    assert record.stages == (SleepInterval("core", 7, True),)
    assert record.attempt.raised


def broken_clock() -> int:
    raise OSError("instrument unavailable")


@pytest.mark.parametrize("clock", [broken_clock, lambda: True, lambda: -1, lambda: 1.5])
def test_invalid_ticks_preserve_success_and_primary_error(clock: Callable[[], int]):
    timing = ScheduledSleepTiming(clock)
    model = ScriptedModel()
    assert apply(model, timing) == (3, 3, 4)
    assert model.value == 1
    restored = ScriptedModel(failure="guard_post")
    with pytest.raises(RuntimeError, match="scripted guard_post"):
        apply(restored, timing)
    assert restored.value == 0
    for record in timing.attempts:
        assert record.attempt.elapsed_ns is None
        assert all(stage.elapsed_ns is None for stage in record.stages)


def test_decreasing_nested_tick_keeps_other_completed_intervals():
    timing = ScheduledSleepTiming(iter((9, 10, 8, 14)).__next__)
    assert apply(ScriptedModel(), timing, guarded=False) == (3, 3, 4)
    (record,) = timing.attempts
    assert record.attempt == SleepInterval("attempt", 5, False)
    assert record.stages == (SleepInterval("core", None, False),)
