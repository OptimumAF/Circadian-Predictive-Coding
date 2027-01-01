"""Finite-action integration with a scripted, detached, label-following learner."""

import json
from dataclasses import replace

import numpy as np
import pytest

from scripts import run_mixed_feedback as demo
from scripted_process_memory import scripted_rss_sampler
from src.core.learner_ports import TrainingDiagnostic


class Scripted:
    def __init__(self):
        self.state: tuple[float, ...] = (0.5,) * 4

    def train_batch(self, features, targets):
        self.state = tuple(float(0.1 + 0.8 * target) for target in targets[:, 0])
        return TrainingDiagnostic("scripted", 0.0)

    def snapshot_state(self):
        return self.state

    def restore_state(self, state):
        self.state = state

    def fork(self):
        owned = Scripted()
        owned.state = self.state
        return owned

    def predict(self, features):
        return np.array([[self.state[int(2 * (y != 0)) + int(x + y > 0)]] for x, y in features])


@pytest.fixture
def scripted(monkeypatch):
    monkeypatch.setattr(demo, "_source", Scripted)
    monkeypatch.setattr(demo, "ProcessRssSampler", scripted_rss_sampler)
    monkeypatch.setattr(demo, "PACKETS", 24)
    monkeypatch.setattr(demo, "POLICY", replace(demo.POLICY, max_prediction_seconds=5.0))


def test_exact_schedule_without_native_or_output(monkeypatch, capsys):
    monkeypatch.setattr(demo, "_source", lambda: pytest.fail("learner requested"))
    assert demo.main(["--describe"]) == 0
    rules = json.loads(capsys.readouterr().out)
    assert rules["limits_per_arm"]["decisions"] == 432
    assert rules["limits_per_arm"]["serving_calls"] == 385
    changed = {
        i: np.flatnonzero(demo._feedback(i, False) != demo._feedback(i, True)).tolist()
        for i in range(1, 193)
    }
    assert [i for i, rows in changed.items() if rows == [2, 3]] == list(range(17, 81))
    assert [i for i, rows in changed.items() if rows == [0]] == [
        16,
        96,
        112,
        128,
        144,
        160,
        176,
        192,
    ]
    assert sum(map(len, changed.values())) == 136
    for axis in ("old", "new"):
        guard = demo._guard(axis, 101)
        assert guard.role == "inner_guard"
        assert np.allclose(np.abs(guard.features).sum(axis=1), 0.7)
        assert set(guard.features.ravel()).isdisjoint({0.6, 0.8, -0.8, -0.6})


def test_exact_paired_ledgers_and_guarded_publication(scripted, tmp_path):
    path = tmp_path / "ledger.json"
    status = demo.main(["--output", str(path)])
    original = path.read_bytes()
    result = json.loads(original)
    assert status == 0, result.get("error")
    assert result["status"] == "complete"
    clean, adverse = result["arms"]
    for arm in result["arms"]:
        assert arm["source_unchanged"]
        assert arm["progress"]["decisions_attempted"] == 54
        assert arm["progress"]["native_completions"] == arm["updates"] == 24
        assert arm["sharing"]["deferrals"] == [["serving_active", 6]]
        assert len(arm["native"]) == 24
        assert len(arm["requests"]) == 48
        assert all(r["actor_version"] == "mixed-original" for r in arm["requests"])
        times = result["scores"][arm["name"]]
        assert times["idle"]["count"] == times["shared"]["count"] == 24
        for i, row in enumerate(arm["stream"], 1):
            (receipt,) = row["training"]["updates"]
            assert receipt["sample_id"] == f"packet-{i}"
            assert receipt["applied_at"] == 10 * i + (2, 4, 6)[(i - 1) % 3]
            assert len(row["choices"]) == 2 + int(i % 4 == 0)
            assert ("guard" in row) == (i % 8 == 0)
        assert arm["stream"][7]["discarded"]
    assert clean["publication"]["generation"] == 1
    assert clean["terminal_version"] == "mixed-updated"
    assert result["scores"]["clean"]["after"]["new"]["accuracy"] == 1
    assert adverse["publication"] is None
    assert adverse["terminal_prediction"] == adverse["initial_prediction"]
    assert "old_task_retention" in adverse["stream"][15]["guard"]["decision"]["reasons"]
    assert "new_task_gain" in adverse["stream"][23]["guard"]["decision"]["reasons"]
    with pytest.raises(SystemExit):
        demo.main(["--output", str(path)])
    assert path.read_bytes() == original


def test_latency_uses_overlap_not_event_notification():
    rows = tuple(
        demo.ServingRequestTiming("shared", 1, i, 100, 100 + i, "v", True) for i in range(1, 101)
    )
    from src.core.serving_latency import NativeCallTiming

    overlap = demo.select_native_overlap(rows, (NativeCallTiming(1, 198, 210, True),))
    assert demo._summary(rows)["p99_ns"] == 99
    assert demo._summary(overlap)["count"] == 2
    assert demo._summary(())["p99_ns"] is None


def test_failed_wake_preserves_attempt_and_withholds_scores(scripted, monkeypatch):
    def fail(*args):
        raise RuntimeError("training interrupted")

    monkeypatch.setattr(Scripted, "train_batch", fail)
    report = demo.run()
    assert report["status"] == "incomplete" and "scores" not in report
    (arm,) = report["arms"]
    assert len(arm["stream"]) == 1 and arm["updates"] == 0
    assert arm["progress"]["native_attempts"] == 1
    assert len(arm["native"]) == 1 and arm["native"][0]["completed"] is False
    assert arm["publication"] is None


@pytest.mark.parametrize("fault", ["terminal", "version", "missing", "wrong_id"])
def test_bad_serving_or_receipt_fails_closed(scripted, monkeypatch, fault):
    if fault in ("terminal", "version"):
        name = "serve" if fault == "terminal" else "predict"
        real = getattr(demo.ResourceSharedRuntime, name)

        def changed(*args, **kwargs):
            return replace(real(*args, **kwargs), actor_version="stale")

        monkeypatch.setattr(demo.ResourceSharedRuntime, name, changed)
    else:
        original = demo.ResourceSharedRuntime.train_action

        def damaged(*args, **kwargs):
            poll = original(*args, **kwargs)
            updates = poll.training.updates
            if not updates:
                return poll
            new = () if fault == "missing" else (replace(updates[0], sample_id="other"),)
            return replace(poll, training=replace(poll.training, updates=new))

        monkeypatch.setattr(demo.ResourceSharedRuntime, "train_action", damaged)
    result = demo.run()
    assert result["status"] == "incomplete" and "scores" not in result
    (arm,) = result["arms"]
    assert arm["updates"] == {"terminal": 24, "version": 0}.get(fault, 1)
    assert arm["progress"]["native_completions"] == arm["updates"]


@pytest.mark.parametrize(
    "phase,damage",
    [
        ("wait", lambda p: replace(p, action_id="wake1")),
        ("wait", lambda p: replace(p, requested_replay_examples=1)),
        ("wait", lambda p: replace(p, progress=replace(p.progress, native_attempts=1))),
        ("denial", lambda p: replace(p, requested_wake_updates=0)),
        ("denial", lambda p: replace(p, training=replace(p.training, deferred_reason=None))),
        ("denial", lambda p: replace(p, requested_sleep_updates=1)),
        ("denial", lambda p: replace(p, requested_gate_setting="paused")),
        ("wake", lambda p: replace(p, requested_wake_updates=True)),
        ("wake", lambda p: replace(p, requested_learning_rate_multiplier=2.0)),
        ("wake", lambda p: replace(p, replay_receipt=object())),
        ("wake", lambda p: replace(p, sleep_receipt=object())),
        ("wake", lambda p: replace(p, training=replace(p.training, deferred_reason="paused"))),
        ("wake", lambda p: replace(p, progress=replace(p.progress, native_completions=True))),
        ("wake", lambda p: replace(p, training=replace(p.training, updates=(object(),)))),
        (
            "wake",
            lambda p: replace(
                p,
                training=replace(
                    p.training,
                    updates=(
                        replace(p.training.updates[0], diagnostic=TrainingDiagnostic("other", 0.0)),
                    ),
                ),
            ),
        ),
    ],
)
def test_mismatched_action_stops_at_paid_boundary(scripted, monkeypatch, phase, damage):
    original = demo.ResourceSharedRuntime.train_action
    calls = []

    def damaged(*args, **kwargs):
        poll = original(*args, **kwargs)
        calls.append(poll.action_id)
        if poll.training.deferred_reason:
            current = "denial"
        else:
            current = "wake" if poll.training.updates else "wait"
        return damage(poll) if current == phase else poll

    monkeypatch.setattr(demo.ResourceSharedRuntime, "train_action", damaged)
    result = demo.run()
    assert result["status"] == "incomplete" and "scores" not in result
    assert result["error"] == "ValueError: controller receipt diverged from mixed stream"
    (arm,) = result["arms"]
    paid, decisions, reads = {"wait": (0, 1, 0), "denial": (3, 8, 7), "wake": (1, 2, 2)}[phase]
    assert len(calls) == arm["progress"]["decisions_returned"] == decisions
    assert arm["updates"] == arm["progress"]["native_completions"] == len(arm["native"]) == paid
    assert len(arm["requests"]) == reads
    assert len(arm["stream"]) == (4 if phase == "denial" else 1)
    assert arm["publication"] is None and "terminal_attempted" not in arm
    assert all("guard_attempted" not in row for row in arm["stream"])
    if phase == "wake":
        (actual,) = arm["stream"][0]["training"]["updates"]
        assert actual["sample_id"] == "packet-1"
        assert actual["diagnostic"]["definition"] == "scripted"
    json.dumps(result, allow_nan=False)


def test_full_size_scripted_pair_has_bounded_reproducible_publication_history(
    scripted, monkeypatch
):
    monkeypatch.setattr(demo, "PACKETS", 192)
    result = demo.run()
    assert result["status"] == "complete", result.get("error")
    clean, corrupted = result["arms"]
    for a, b in zip(clean["stream"], corrupted["stream"], strict=True):
        i = a["index"]
        assert a["choices"] == b["choices"]
        assert a["arrived"] == b["arrived"]
        if i % 8 == 0:
            assert a["guard"]["decision"]["accepted"]
            assert b["guard"]["decision"]["accepted"] == (i % 16 != 0 and not 17 <= i <= 80)
            assert len(b["guard"]["training_ids"]) == i
    assert (
        len(json.dumps(result, separators=(",", ":"), allow_nan=False).encode()) < demo.REPORT_BYTES
    )
