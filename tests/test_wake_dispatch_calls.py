"""Scripted update ports only. No learner arithmetic, replay or heldout reads."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from src.app.coupled_attribution import AttributionBatch, WakeCalls, run_attribution_stream
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget, ToyExecutionStopped
from src.core.learner_ports import TrainingDiagnostic


class _DispatchError(RuntimeError):
    pass


class _Port:
    """Distinct stateless forks report entry and may stop at one scripted edge."""

    def __init__(self, dispatch):
        self.dispatch = dispatch

    def fork(self):
        return _Port(self.dispatch)

    def snapshot_state(self):
        return 0

    def restore_state(self, state):
        assert state == 0

    def train_batch(self, features, targets):
        return self.dispatch()

    def predict(self, features):
        raise AssertionError("training-only controls must not dispatch any predictions")


class _Script:
    def __init__(self, calls, *, limit=2, fail_at=None, expire_at=None):
        self.calls = calls
        self.fail_at = fail_at
        self.expire_at = expire_at
        self.trace: list[tuple[int | None, int]] = []
        self.now = 0.0
        self.budget = ToyBudgetSession(
            ToyExecutionBudget(max_training_updates=limit, max_wall_seconds=1.0),
            lambda: self.now,
        )

    def dispatch(self):
        # Capture counters *at entry*, before a diagnostic can be returned or charged.
        observed = None if self.calls is None else self.calls.attempted
        self.trace.append((observed, self.budget.updates_completed))
        if len(self.trace) == self.fail_at:
            raise _DispatchError("inert dispatch failed")
        if len(self.trace) == self.expire_at:
            self.now = 1.0
        return TrainingDiagnostic("literal_only", 0.0)

    def run(self):
        training = tuple(
            AttributionBatch("train", "toy", (name,), np.array([[0.25]]), np.array([[0.0]]))
            for name in ("left", "right")
        )
        # The first tick has no label. An empty drain must not count as a call.
        return run_attribution_stream(
            _Port(self.dispatch),
            training,
            (),
            training_only=True,
            checkpoint_updates=(0, 2),
            label_delay=1,
            budget=self.budget,
            wake_calls=self.calls,
        )

    def check(self, attempts: int, commits: int) -> None:
        assert self.trace == [(n, n - 1) for n in range(1, attempts + 1)]
        assert asdict(self.calls) == {"attempted": attempts}
        assert self.budget.updates_completed == commits
        assert self.budget.replay_examples_completed == 0


@pytest.mark.parametrize("limit", [0, 1])
def test_update_limit_refuses_before_dispatch_without_spending_an_attempt(limit) -> None:
    script = _Script(WakeCalls(), limit=limit)
    with pytest.raises(ToyExecutionStopped) as refused:
        script.run()
    assert refused.value.stop.reason == "max_training_updates"
    assert refused.value.stop.updates_completed == limit
    script.check(limit, limit)


@pytest.mark.parametrize("boundary", [1, 2])
def test_raised_call_is_visible_before_any_new_commit(boundary) -> None:
    script = _Script(WakeCalls(), fail_at=boundary)
    with pytest.raises(_DispatchError, match="inert dispatch failed"):
        script.run()
    script.check(boundary, boundary - 1)


@pytest.mark.parametrize("boundary", [1, 2])
def test_expiry_after_return_preserves_one_attempt_and_one_commit_per_call(boundary) -> None:
    script = _Script(WakeCalls(), expire_at=boundary)
    with pytest.raises(ToyExecutionStopped) as refused:
        script.run()
    assert refused.value.stop.reason == "max_wall_seconds"
    assert refused.value.stop.updates_completed == boundary
    script.check(boundary, boundary)


@pytest.mark.parametrize("enabled", [False, True])
def test_delayed_success_keeps_the_original_report_and_counter_separate(enabled) -> None:
    script = _Script(WakeCalls() if enabled else None)
    report = script.run()
    if enabled:
        script.check(2, 2)
    else:
        assert script.trace == [(None, 0), (None, 1)]
    assert report.keys() == {
        "completed_updates",
        "training_examples",
        "score_forward_calls",
        "checkpoints",
        "applied_updates",
        "evaluation_scope",
    }
    assert report["completed_updates"] == len(report["applied_updates"]) == 2
    assert report["checkpoints"] == [] and report["score_forward_calls"] == 0


@pytest.mark.parametrize("attempted", [False, 1, -1])
def test_stale_or_boolean_counter_cannot_authorize_work(attempted) -> None:
    script = _Script(WakeCalls(attempted=attempted))
    with pytest.raises(ValueError, match="wake_calls"):
        script.run()
    assert script.trace == []
    assert script.calls.attempted is attempted
    assert script.budget.updates_completed == script.budget.replay_examples_completed == 0


def test_lookalike_counter_fails_before_dispatch() -> None:
    script = _Script(SimpleNamespace(attempted=0))
    with pytest.raises(ValueError, match="wake_calls"):
        script.run()
    assert script.trace == []
    assert script.calls.attempted == script.budget.updates_completed == 0
