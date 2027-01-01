"""Scripted TRAIN counters and timer samples only. No native learner or study.

At most 12 setups, 15 one-row wakes, 15 two-row replays, 30 scripted reads and
six refused or stubbed adapter entries. Only the paid replay port is timed.
"""

import json

import pytest

from src.adapters import continuous_learnability_demo as demo
from src.app import continuous_stream_rehearsal as replay
from src.app.actor_shadow import ActorShadowRuntime
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget, ToyExecutionStopped
from src.core.experience import LogicalClock
from test_continuous_stream_rehearsal import DEFINITION, CounterPort, episode, wake_once


def _case(monkeypatch, ticks, *, total=1, cap=2, enabled=True, fail_observer=False):
    wake = ToyBudgetSession(ToyExecutionBudget(max_training_updates=total), lambda: 0.0)
    paid = ToyBudgetSession(ToyExecutionBudget(max_replay_examples=cap), lambda: 0.0)
    source = CounterPort()
    source.control["replay_budget"] = paid
    trace = []
    samples = iter(ticks)

    def record(boundary):
        trace.append((boundary, paid.replay_examples_completed, len(source.control["trace"])))

    def timer():
        record("clock")
        tick = next(samples)
        if isinstance(tick, Exception):
            raise tick
        return tick

    def observe():
        record("observer")
        if fail_observer:
            raise RuntimeError("observer rejected returned work")

    monkeypatch.setattr(replay, "perf_counter_ns", timer)
    rehearsal = replay.ContinuousStreamRehearsal(
        source,
        wake,
        replay.ContinuousReplayPlan(1, cap),
        replay_budget=paid,
        total_updates=total,
        fixed_training_episodes=(episode(),),
        states_equal=lambda a, b: a == b,
        expected_definition=DEFINITION,
        native_return_observer=observe,
        profile_replay=enabled,
    )
    clock = LogicalClock()
    runtime = ActorShadowRuntime(
        source,
        actor_version="actor",
        candidate_version="candidate",
        clock=clock,
        budget=wake,
        max_experiences=total,
        max_consolidations=total,
    )
    scheduled = rehearsal.bind(runtime)
    assert scheduled == total

    def advance(index=0):
        wake_once(runtime, clock, index)
        rehearsal.after_update(runtime, index + 1)

    return rehearsal, runtime, source.control, advance, trace


def test_should_bracket_only_charged_native_calls_and_detach_schedule_snapshots(monkeypatch):
    helper, runtime, control, advance, trace = _case(
        monkeypatch, [4, 4, 3, 8, 12, 17], total=3, cap=6
    )
    advance()
    first = helper.replay_timing
    assert first == {
        "clock": "perf_counter_ns",
        "scope": "train_batch",
        "attempted_calls": 1,
        "missing_intervals": 0,
        "intervals": [
            {"attempted": True, "raised": False, "elapsed_ns": 0},
            {"attempted": False, "raised": None, "elapsed_ns": None},
            {"attempted": False, "raised": None, "elapsed_ns": None},
        ],
    }
    assert type(first["intervals"][0]["elapsed_ns"]) is int
    first["intervals"][0]["elapsed_ns"] = 123
    advance(1)
    advance(2)
    helper.before_update(runtime, 3)
    # 3 regresses from the previous stop (4). Its own stop (8) cannot repair it.
    profile = helper.replay_timing
    assert profile["attempted_calls"] == 3 and profile["missing_intervals"] == 1
    assert profile["intervals"] == [
        {"attempted": True, "raised": False, "elapsed_ns": 0},
        {"attempted": True, "raised": False, "elapsed_ns": None},
        {"attempted": True, "raised": False, "elapsed_ns": 5},
    ]
    assert first["intervals"][1]["attempted"] is False
    assert json.loads(json.dumps(profile, allow_nan=False)) == profile
    assert trace == [
        ("clock", 2, 1),
        ("clock", 2, 2),
        ("observer", 2, 2),
        ("clock", 4, 3),
        ("clock", 4, 4),
        ("observer", 4, 4),
        ("clock", 6, 5),
        ("clock", 6, 6),
        ("observer", 6, 6),
    ]
    assert [row["charged"] for row in control["trace"]] == [0, 2, 2, 4, 4, 6]
    assert helper.report["committed_updates"] == len(runtime.applied_consolidations) == 3
    assert runtime.candidate_snapshot().state.training_examples == 9
    assert runtime.actor.snapshot_state().state.completed_updates == 0
    assert "replay_timing" not in helper.report


def test_should_skip_the_timer_and_preserve_the_ordinary_ledger_when_disabled(monkeypatch):
    helper, _, _, advance, trace = _case(monkeypatch, (), enabled=False)
    advance()
    assert trace == [("observer", 2, 2)]
    assert helper.replay_timing is None
    assert helper.report["committed_updates"] == 1
    assert "replay_timing" not in helper.report


def test_should_leave_a_precharge_budget_refusal_unmeasured(monkeypatch):
    helper, runtime, _, advance, trace = _case(monkeypatch, [0, 3], total=2)
    advance()
    with pytest.raises(ToyExecutionStopped):
        advance(1)
    assert trace == [("clock", 2, 1), ("clock", 2, 2), ("observer", 2, 2)]
    assert helper.replay_timing["intervals"][1] == {
        "attempted": False,
        "raised": None,
        "elapsed_ns": None,
    }
    assert helper.replay_timing["attempted_calls"] == 1
    assert helper.replay_timing["missing_intervals"] == 0
    assert helper.report["charged_exposures"] == 2 and len(runtime.applied_consolidations) == 1


@pytest.mark.parametrize("stop, expected", [(11, 3), (OSError("no clock"), None)])
def test_should_keep_the_paid_native_failure_even_if_the_clock_fails(monkeypatch, stop, expected):
    helper, runtime, control, advance, trace = _case(monkeypatch, [8, stop])
    control["fail_replay"] = True
    with pytest.raises(RuntimeError, match="paid fake native replay failed"):
        advance()
    assert helper.replay_timing["intervals"] == [
        {"attempted": True, "raised": True, "elapsed_ns": expected}
    ]
    assert helper.replay_timing["missing_intervals"] == int(expected is None)
    assert helper.report["attempted_updates"] == 1 and helper.report["returned_updates"] == 0
    assert helper.report["charged_exposures"] == 2 and runtime.applied_consolidations == ()
    assert trace == [("clock", 2, 1), ("clock", 2, 2)]


def test_should_distinguish_observer_failure_from_a_raised_native_update(monkeypatch):
    helper, runtime, _, advance, trace = _case(monkeypatch, [5, 19], fail_observer=True)
    with pytest.raises(RuntimeError, match="observer rejected"):
        advance()
    assert helper.replay_timing["intervals"] == [
        {"attempted": True, "raised": False, "elapsed_ns": 14}
    ]
    assert helper.report["returned_updates"] == 1 and helper.report["committed_updates"] == 0
    assert helper.report["charged_exposures"] == 2 and runtime.applied_consolidations == ()
    assert trace == [("clock", 2, 1), ("clock", 2, 2), ("observer", 2, 2)]


@pytest.mark.parametrize(
    "ticks",
    [(OSError("clock"), 2), (True, 2), (-1, 2), (5, 4), (1, 2.0), (0, 2**63)],
)
def test_should_keep_native_success_without_fabricating_an_interval(monkeypatch, ticks):
    helper, runtime, _, advance, trace = _case(monkeypatch, ticks)
    advance()
    assert helper.replay_timing["missing_intervals"] == 1
    assert helper.replay_timing["intervals"] == [
        {"attempted": True, "raised": False, "elapsed_ns": None}
    ]
    assert trace == [("clock", 2, 1), ("clock", 2, 2), ("observer", 2, 2)]
    assert helper.report["charged_exposures"] == 2
    assert helper.report["committed_updates"] == len(runtime.applied_consolidations) == 1


@pytest.mark.parametrize(
    "entry", [demo.run_continuous_learnability, demo.run_continuous_learnability_demo]
)
def test_should_refuse_invalid_or_unbound_profiling_before_episode_access(monkeypatch, entry):
    def refuse(*args):
        pytest.fail("unexpected episode access")

    monkeypatch.setattr(demo, "_training_episodes", refuse)
    with pytest.raises(ValueError, match="profile_replay"):
        entry(None, None, profile_replay=True)
    with pytest.raises(ValueError, match="profile_replay"):
        entry(None, None, profile_replay=1, replay_plan=replay.ContinuousReplayPlan(1, 2))


def test_should_forward_only_the_opt_in_profile_to_the_owned_runner(monkeypatch):
    plan = replay.ContinuousReplayPlan(1, 2)
    calls = []

    def run(*_args, **options):
        calls.append(options)
        return demo.ContinuousLearnabilityResult({"complete": False}, None)

    monkeypatch.setattr(demo, "run_continuous_learnability", run)
    for enabled in (False, True):
        report = demo.run_continuous_learnability_demo(
            None, None, replay_plan=plan, profile_replay=enabled
        )
        assert report == {"complete": False}
    assert calls == [
        {"expected_standardization": None, "replay_plan": plan},
        {"expected_standardization": None, "replay_plan": plan, "profile_replay": True},
    ]
