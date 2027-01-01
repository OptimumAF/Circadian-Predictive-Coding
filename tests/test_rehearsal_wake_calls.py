"""Observe fixed rehearsal accounting through invented scalar ports only."""

from types import SimpleNamespace
from typing import Any

import pytest

from src.adapters import stream_rehearsal_pilot as pilot
from src.adapters import stream_removal_confirmation as removal
from src.app.coupled_attribution import WakeCalls

_Row = dict[str, Any]


def _script(monkeypatch, row: _Row, fault: str, wake: int, attempted: int, replay: int) -> None:
    """Replace both budgets, stream, learner and replay. Never touch a numerical port."""
    disabled = row["policy"] == "none"
    token = object()
    owner = SimpleNamespace(snapshot_state=lambda: token)
    session = SimpleNamespace(
        attach_memory=lambda _: None,
        before_final=lambda: None,
        updates_completed=0,
        replay_examples_completed=0,
    )
    report = dict(attempted_updates=0, returned_updates=0, committed_updates=0)
    seen: list[WakeCalls] = []

    def stream(*args, **kwargs):
        if fault == "setup":
            raise RuntimeError(fault)
        return token, token

    def scripted(learner, training, heldout, *, budget, score_calls, wake_calls, rehearsal, **kw):
        assert learner is owner and training is heldout is token
        assert type(wake_calls) is WakeCalls and wake_calls.attempted == 0
        assert (rehearsal is None) is disabled
        seen.append(wake_calls)
        budget.updates_completed = wake
        wake_calls.attempted = attempted
        if rehearsal is not None:
            session.replay_examples_completed = replay
            report.update(
                attempted_updates=replay,
                returned_updates=replay - int(fault == "replay"),
                committed_updates=replay - (2 if fault == "replay" else 0),
            )
        if fault == "score":
            score_calls.attempted = 2
            score_calls.returned = 1
        if fault:
            raise RuntimeError(fault)
        return {"score_forward_calls": 8}

    monkeypatch.setattr(pilot, "monotonic", lambda: 0.0)
    monkeypatch.setattr(pilot, "ToyBudgetSession", lambda *_: session)
    monkeypatch.setattr(pilot, "build_stream", stream)
    monkeypatch.setattr(pilot, "build_learner", lambda *_: owner)
    monkeypatch.setattr(pilot, "pickle", SimpleNamespace(dumps=lambda value: value))
    monkeypatch.setattr(pilot, "replay_policy", lambda **_: token)
    monkeypatch.setattr(pilot, "StreamRehearsal", lambda *a, **kw: SimpleNamespace(report=report))
    monkeypatch.setattr(pilot, "run_attribution_stream", scripted)
    monkeypatch.setattr(pilot, "_outcomes", lambda _: {})
    pilot._run_one(
        row,
        token,
        1.0,
        token,
        confirmation=disabled,
        no_replay=disabled,
        recent_only=row["policy"] == "recent_only",
    )
    assert len(seen) == int(fault != "setup")


@pytest.mark.parametrize(
    "policy,fault,wake,attempted,replay",
    [
        ("rotating", "setup", 0, 0, 0),
        ("none", "first", 0, 1, 0),
        ("recent_only", "later", 3, 4, 2),
        ("rotating", "replay", 3, 3, 2),
        ("none", "after_commit", 1, 1, 0),
        ("rotating", "score", 18, 18, 12),
    ],
)
def test_failed_arms_keep_dispatches_distinct_from_charges(
    monkeypatch, policy, fault, wake, attempted, replay
):
    rows = removal._rows() if policy == "none" else pilot._paired_rows()
    failed = next(row for row in rows if row["policy"] == policy)
    _script(monkeypatch, failed, fault, wake, attempted, replay)
    assert failed["status"] == "failed" and failed["reason"] == f"RuntimeError: {fault}"
    assert failed["wake_attempted_updates"] == attempted and failed["wake_updates"] == wake
    assert all(key not in failed for key in ("stream_result", "wake_calls", "score_calls"))
    assert all(row["status"] == "not_run" for row in rows if row is not failed)

    total = pilot._paired_totals(rows)
    assert total["known_wake_attempted_updates"] == attempted
    assert total["known_native_train_calls"] == attempted + replay
    assert total["native_train_calls"] is total["final_score_forwards"] is None
    assert total["known_completed_score_forwards"] == int(fault == "score")
    assert total["wake_updates"] == wake
    assert total["replay_attempted_updates"] == total["replay_charged_examples"] == replay
    assert total["replay_returned_updates"] == (1 if fault == "replay" else replay)
    committed = 0 if fault == "replay" else replay
    assert total["replay_committed_updates"] == committed
    assert total["total_committed_updates"] == wake + committed
    assert total["row_exposures_charged"] == 8 * wake + replay


def test_complete_receipt_keeps_its_existing_shape_and_exact_totals(monkeypatch):
    row = pilot._paired_rows()[0]
    _script(monkeypatch, row, "", 18, 18, 12)
    assert row["status"] == "complete"
    assert "wake_attempted_updates" not in row and "wake_calls" not in row
    total = pilot._paired_totals([row])
    assert "known_wake_attempted_updates" not in total
    assert total["known_native_train_calls"] == total["native_train_calls"] == 30
    assert total["known_completed_score_forwards"] == total["final_score_forwards"] == 8
    assert total["total_committed_updates"] == 30 and total["row_exposures_charged"] == 156


def test_missing_or_partial_instrumentation_preserves_each_committed_prefix():
    rows = removal._rows()
    complete, legacy, failed = rows[:3]
    complete.update(status="complete", wake_updates=18, stream_result={"score_forward_calls": 8})
    legacy.update(status="failed", wake_updates=7)
    failed.update(status="failed", wake_updates=2, wake_attempted_updates=3)
    total = pilot._paired_totals(rows)
    assert total["wake_updates"] == total["total_committed_updates"] == 27
    assert total["known_wake_attempted_updates"] == total["known_native_train_calls"] == 28
    assert total["known_completed_score_forwards"] == 8
    assert total["native_train_calls"] is total["final_score_forwards"] is None
