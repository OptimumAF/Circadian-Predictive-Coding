"""Focused boundaries for two private fixed TRAIN updates."""

from dataclasses import replace

import numpy as np
import pytest

from scripts import push_cube_training_readouts as readouts
from src.adapters import numpy_continuous_bc as bp
from src.adapters.numpy_continuous_bc import NumpyContinuousBCLearner
from src.core.learner_ports import TrainingUpdateFailed
from test_complete_b22_neural import groups, source


def train_groups():
    roster = []
    for group_index, (name, episode) in enumerate(groups()):
        # Distinct commands make row substitution visible to the native batch spy.
        rows = tuple(
            replace(row, action=(0.125, (group_index * 50 + row.step) / 400, 0.0, -1.0))
            for row in episode.transitions
        )
        episode = replace(episode, transitions=rows)
        if name == "push":
            episode = replace(
                episode, episode_id="push-cube-teacher-17", context="push-cube-train-17"
            )
        roster.append((name, episode))
    return tuple(roster)


@pytest.fixture(autouse=True)
def refuse_initialization(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("private continuation initialized a learner or RNG")

    monkeypatch.setattr(NumpyContinuousBCLearner, "__init__", forbidden)
    monkeypatch.setattr(np.random, "default_rng", forbidden)


def test_should_match_exposure_and_score_identical_rows_without_mutating_source(monkeypatch):
    learner = source()
    before = learner.snapshot_state()
    birth = learner._full_source_owners()
    roster = train_groups()
    admitted = dict(roster)
    updates: list[tuple[NumpyContinuousBCLearner, list, list]] = []
    predictions: list[tuple[NumpyContinuousBCLearner, list]] = []
    native_train = NumpyContinuousBCLearner.train_batch
    native_predict = NumpyContinuousBCLearner.predict

    def train(child, features, targets, **kwargs):
        assert child is not learner and len(updates) < 2 and len(features) == 7 and not kwargs
        updates.append((child, features.tolist(), targets.tolist()))
        return native_train(child, features, targets)

    def predict(child, features):
        assert len(predictions) < 3 and len(features) == 22
        predictions.append((child, features.tolist()))
        return native_predict(child, features)

    monkeypatch.setattr(NumpyContinuousBCLearner, "train_batch", train)
    monkeypatch.setattr(NumpyContinuousBCLearner, "predict", predict)
    report = readouts.run_push17_private_continuation(learner, roster)

    assert report["complete"] and report["source_exact"]
    assert tuple(report["scores"]) == ("before", "push_window", "ordinary_b22")
    assert report["update_rows"]["push_window"] == tuple(
        ("push", index) for index in (2, 3, 5, 6, 7, 8, 9)
    )
    assert report["update_rows"]["ordinary_b22"] == tuple((name, 1) for name, _ in roster)
    keys = [key for keys in report["readout_rows"].values() for key in keys]
    assert len(set(keys)) == 22
    assert ("push", 4) in keys
    assert all(set(keys).isdisjoint(used) for used in report["update_rows"].values())
    assert updates[0][0] is not updates[1][0]
    for (child, features, targets), used in zip(
        updates, report["update_rows"].values(), strict=True
    ):
        rows = [admitted[group].transitions[index] for group, index in used]
        assert features == [list(row.observation) for row in rows]
        assert targets == [list(row.action) for row in rows]
        state = child.snapshot_state()
        assert (state.completed_updates, state.training_examples) == (1, 7)
    expected = [list(admitted[g].transitions[i].observation) for g, i in keys]
    assert predictions == [
        (learner, expected),
        (updates[0][0], expected),
        (updates[1][0], expected),
    ]
    assert report["prediction_rows_returned"] == 66
    assert report["command_work"]["conversion_returns"] == 534
    assert (
        report["scores"]["push_window"]["push_row4"]
        != report["scores"]["ordinary_b22"]["push_row4"]
    )
    learner._require_full_source(before, birth)


def test_should_complete_only_ordinary_endpoint_with_seven_snapshots(monkeypatch):
    learner = source()
    birth = learner._full_source_owners()
    before = learner.snapshot_state()
    roster = train_groups()
    admitted = dict(roster)
    calls: list[str] = []
    snapshots = 0
    native_train = NumpyContinuousBCLearner.train_batch
    native_predict = NumpyContinuousBCLearner.predict
    native_snapshot = bp._snapshot

    def snapshot(*args):
        nonlocal snapshots
        snapshots += 1
        assert snapshots <= 6
        return native_snapshot(*args)

    # The seventh observation validates the live SGD source without copying it.
    # Count it only inside the commit guard, never in a full-owner check.
    native_guard = NumpyContinuousBCLearner._require_head_source
    native_fields = bp._snapshot_fields
    guards: list[int] = []

    def guard(child, witness, state, policy):
        assert state is child._state and state is not witness

        def fields(value, expected, *, copy_arrays):
            assert value is state and copy_arrays is False
            assert not guards and snapshots == 4
            guards.append(snapshots)
            return native_fields(value, expected, copy_arrays=copy_arrays)

        with monkeypatch.context() as local:
            local.setattr(bp, "_snapshot_fields", fields)
            native_guard(child, witness, state, policy)

    def train(child, features, targets):
        assert not calls and child is not learner
        calls.append("train")
        rows = [episode.transitions[1] for _, episode in roster]
        assert features.tolist() == [list(row.observation) for row in rows]
        assert targets.tolist() == [list(row.action) for row in rows]
        return native_train(child, features, targets)

    panels = {
        "push": (0, 4, *range(10, 18)),
        "a": (0, 7, 14),
        "b": (0, 25, 49),
        "train20": (0, 7, 14),
        "b22": (0, 11, 21),
    }
    expected = [
        list(admitted[group].transitions[i].observation)
        for group, indices in panels.items()
        for i in indices
    ]

    def predict(child, features):
        assert calls == ["train"] and child is not learner
        calls.append("score")
        assert features.tolist() == expected
        return native_predict(child, features)

    monkeypatch.setattr(bp, "_snapshot", snapshot)
    monkeypatch.setattr(NumpyContinuousBCLearner, "_require_head_source", guard)
    monkeypatch.setattr(NumpyContinuousBCLearner, "train_batch", train)
    monkeypatch.setattr(NumpyContinuousBCLearner, "predict", predict)
    report = readouts.run_push17_private_continuation(learner, roster, ordinary_only=True)

    assert report["complete"] and report["source_exact"]
    assert calls == ["train", "score"] and snapshots == 6 and guards == [4]
    assert tuple(report["scores"]) == tuple(report["arms"]) == ("ordinary_b22",)
    assert report["arms"]["ordinary_b22"]["returned_rows"] == 7
    assert report["prediction_rows_returned"] == 22
    assert report["command_work"]["conversion_returns"] == 178
    learner._require_full_source(before, birth)


def test_should_refuse_truthy_ordinary_selector():
    with pytest.raises(ValueError, match="ordinary_only must be an exact bool"):
        readouts.run_push17_private_continuation(None, (), ordinary_only=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("role", ["probe_train", "probe_test", "inner_guard", "final_test"])
def test_should_refuse_non_train_roster_before_any_prediction(role, monkeypatch):
    roster = train_groups()
    name, episode = roster[0]

    def forbidden(*args, **kwargs):
        pytest.fail("unreleased role reached a numerical path")

    monkeypatch.setattr(NumpyContinuousBCLearner, "predict", forbidden)
    with pytest.raises(ValueError, match="TRAIN"):
        readouts.run_push17_private_continuation(
            source(), ((name, replace(episode, role=role)), *roster[1:])
        )


def test_should_refuse_a_fork_with_shared_optimizer_storage(monkeypatch):
    learner = source()
    original = NumpyContinuousBCLearner.fork

    def alias(owner):
        child = original(owner)
        child._state = replace(child._state, parameters=owner._state.parameters)
        return child

    monkeypatch.setattr(NumpyContinuousBCLearner, "fork", alias)
    report = readouts.run_push17_private_continuation(learner, train_groups())

    assert not report["complete"] and report["source_exact"]
    assert "shares optimizer arrays" in report["error"]
    assert report["arms"]["push_window"]["update_attempts"] == 0
    assert report["arms"]["ordinary_b22"]["fork_attempts"] == 0


def test_should_preserve_completed_first_arm_and_paid_failed_second_work(monkeypatch):
    learner = source()
    native_train = NumpyContinuousBCLearner.train_batch
    attempts = 0

    def train(child, features, targets):
        nonlocal attempts
        attempts += 1
        assert attempts <= 2 and len(features) == 7
        if attempts == 2:
            raise TrainingUpdateFailed("injected failed update", "test", {"published_updates": 0})
        return native_train(child, features, targets)

    monkeypatch.setattr(NumpyContinuousBCLearner, "train_batch", train)
    report = readouts.run_push17_private_continuation(learner, train_groups())

    assert not report["complete"] and report["source_exact"]
    assert list(report["scores"]) == ["before", "push_window"]
    assert report["arms"]["push_window"]["returned_rows"] == 7
    failed = report["arms"]["ordinary_b22"]
    assert (failed["attempted_rows"], failed["returned_rows"]) == (7, 0)
    assert failed["native_failure_work"] == {"published_updates": 0}


def test_should_refuse_source_replacement_before_any_child_update(monkeypatch):
    learner = source()
    original = NumpyContinuousBCLearner.fork

    def replaced(owner):
        child = original(owner)
        owner._state = owner.snapshot_state()
        return child

    monkeypatch.setattr(NumpyContinuousBCLearner, "fork", replaced)
    report = readouts.run_push17_private_continuation(learner, train_groups())

    assert not report["complete"] and not report["source_exact"]
    assert "owner replaced" in report["source_error"]
    assert report["arms"]["push_window"]["update_attempts"] == 0
