"""Resume one paid recurrent TRAIN prefix while two labels are still pending."""

from copy import deepcopy
import sys

import numpy as np

from src.adapters import minigrid_recurrent_readout as readout
from src.app.coupled_attribution import _same_value
from test_recurrent_readout import scripted as scripted
from test_recurrent_readout_sequential import joint_cohort


def _forbid(*args, **kwargs):
    raise AssertionError("joint continuation crossed a scripted-only boundary")


def _bound_ports(scripted, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(np.linalg, "lstsq", _forbid)
    monkeypatch.setattr(readout.public.native, "require_torch", _forbid)
    scripted.predict_override = _forbid

    cold = readout.public.native.TorchRecurrentLearner
    assert getattr(cold, "constructed", None) == 0

    def marker(policy):
        assert getattr(cold, "constructed") < 2
        return cold(policy)

    monkeypatch.setattr(readout.public.native, "TorchRecurrentLearner", marker)

    def features(state, raw):
        assert len(scripted.features) < 13 and raw.shape == (9, 148)
        return scripted.feature_port(state, raw)

    def fit(hidden, targets, classes):
        rows = (9, 9, 9, 18, 9, 27, 9, 27)[len(scripted.fits)]
        assert hidden.shape == (rows, 8) and targets.shape == (rows, 1) and classes == 7
        return scripted.fit_port(hidden, targets, classes)

    scripted.feature_override = features
    scripted.fit_override = fit
    return cold


def _resume_paid_prefix(stream, helper, replay):
    # Wake three is the first paid joint fit. All five inputs have arrived,
    # but only the first three carry released labels and bank membership.
    runtime, wake = stream._runtime, stream._budget
    candidate, inbox, bank = runtime._candidate, runtime._inbox, helper._buffer
    receipts = stream.applied_consolidations
    retained = helper.retention
    assert len(receipts) == 1 and retained.example_count == 27
    assert retained.retained_bytes <= 66_984
    token = stream.pause()
    saved = token.snapshot_state()
    cursor = saved["inbox_cursor"]
    assert saved["next_tick"] == 5 and len(cursor.experiences) == 5
    assert len(cursor.applied) == len(cursor.labels) == 3
    assert all(row.permissions.replay for row in cursor.experiences)
    assert saved["candidate_state"].training_examples == 45
    events = saved["rehearsal_state"].events
    assert [row["charged_exposures"] for row in events] == [0, 0, 18, 0, 0]
    # A caller may edit its detached observation without altering the paid prefix.
    events[2]["charged_exposures"] = 0

    stream.resume(token)
    assert stream._runtime is runtime and runtime._candidate is not candidate
    assert runtime._inbox is not inbox and runtime._inbox._learner is runtime._candidate
    assert stream._rehearsal is helper and helper._buffer is not bank
    assert helper.retention == retained and stream.applied_consolidations == receipts
    assert helper.report["events"][2]["charged_exposures"] == 18
    assert stream._budget is wake and helper._replay_budget is replay
    assert stream._budget_bindings() == saved["budget_bindings"]
    assert wake.updates_completed == 3 and replay.replay_examples_completed == 18
    assert _same_value(stream.candidate_snapshot(), saved["candidate_state"])
    assert _same_value(runtime._inbox.capture_cursor(), cursor)
    for key, old in bank._rows.items():
        new = helper._buffer._rows[key]
        assert all(not np.shares_memory(a, b) for a, b in zip(old, new, strict=True))


def test_joint_resume_keeps_paid_replay_and_only_releases_the_two_remaining_labels(
    scripted, monkeypatch
):
    cold = _bound_ports(scripted, monkeypatch)
    rng = deepcopy(np.random.get_state())
    source, stream, helper, replay = joint_cohort()
    initial = source.snapshot_state()
    actor = stream._runtime.actor
    serving = actor.snapshot_state()

    stream.run_until(3)
    _resume_paid_prefix(stream, helper, replay)
    assert len(scripted.fits) == 4 and len(scripted.features) == 5
    stream.run_until(5)
    final = stream.candidate_snapshot()
    report = stream.finish()
    rows = report["rehearsal"]["events"]
    assert [row["charged_exposures"] for row in rows] == [0, 0, 18, 27, 27]
    assert [row["joint_recurrent"]["retained_episode_ids"] for row in rows[2:]] == [
        ["minigrid-source-A-blue"],
        ["minigrid-source-B-blue", "minigrid-source-A-blue"],
        ["minigrid-source-C_train-blue", "minigrid-source-B-blue"],
    ]
    assert [row["arrived_at"] for row in report["applied_updates"]] == [2, 3, 4, 5, 6]
    assert len(report["applied_consolidations"]) == 3
    assert report["training_examples"] == 45 and replay.replay_examples_completed == 72
    assert (final.completed_updates, final.training_examples) == (8, 117)
    assert len(scripted.features) == 13 and len(scripted.fits) == 8
    assert helper.retention.example_count == 45 and helper.retention.retained_bytes <= 111_640
    assert report["score_forward_calls"] == 0 and not scripted.predictions
    assert getattr(cold, "constructed", None) == 2
    assert _same_value(source.snapshot_state(), initial)
    assert stream._runtime.actor is actor and _same_value(actor.snapshot_state(), serving)
    assert _same_value(np.random.get_state(), rng)
