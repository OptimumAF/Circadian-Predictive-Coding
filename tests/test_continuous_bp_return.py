"""Literal full-network return through the existing delayed-label loop."""

from dataclasses import replace

import numpy as np
import pytest

from src.adapters import continuous_probe as probe
from src.adapters import numpy_continuous_bc as bp
from src.core import continuous_bc as bc
from src.core.continuous_demonstration import continuous_training_pairs
from test_private_continuous_rehearsal import episode, plan, run, source


@pytest.fixture
def work(monkeypatch):
    caps = dict(ggn=4, sgd=3, forwards=400, gradients=30, solves=4, snapshots=12000)
    counts = dict.fromkeys(caps, 0)

    def forbidden(*args, **kwargs):
        pytest.fail("literal return must not initialize or draw RNG")

    monkeypatch.setattr(bp.NumpyContinuousBCLearner, "__init__", forbidden)
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    for module, name, key in (
        (bp.NumpyContinuousBCLearner, "_apply_full_gauss_newton_batch", "ggn"),
        (bp.NumpyContinuousBCLearner, "train_batch", "sgd"),
        (bc, "_forward", "forwards"),
        (bc, "continuous_bc_loss_and_gradients", "gradients"),
        (np.linalg, "lstsq", "solves"),
        (bp, "_snapshot", "snapshots"),
    ):
        original = getattr(module, name)

        def counted(*args, _original=original, _key=key, **kwargs):
            counts[_key] += 1
            if counts[_key] > caps[_key]:
                pytest.fail(f"literal return exceeds {_key} allowance")
            return _original(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)
    return counts


def test_should_return_on_old_train_and_score_b_on_the_private_successor(monkeypatch, work):
    owner = source()
    before = owner.snapshot_state()
    old = episode("train")
    expected_features, expected_targets = continuous_training_pairs(old, role="train")
    sgd = bp.NumpyContinuousBCLearner.train_batch
    phases: list[tuple[str, int, int]] = []

    def train(learner, features, targets):
        assert learner is not owner
        assert phases == [("before_probe", 2, 4), ("after_probe", 3, 8)]
        np.testing.assert_array_equal(features, expected_features)
        np.testing.assert_array_equal(targets, expected_targets)
        return sgd(learner, features, targets)

    def observe(readout, phase, guard):
        guard()
        state = readout.snapshot_state()
        phases.append((phase, state.completed_updates, state.training_examples))
        assert probe.same_continuous_state(owner.snapshot_state(), before)

    monkeypatch.setattr(bp.NumpyContinuousBCLearner, "train_batch", train)
    result, replay_budget = run(owner, return_training=old, endpoint_observer=observe)
    assert result["complete"], result.get("error")
    assert phases == [("before_probe", 2, 4), ("after_probe", 3, 8), ("after_return", 4, 10)]
    acquisition, returned = result["probe"], result["return_phase"]
    assert acquisition["checkpoints"][-1]["scores"] == returned["checkpoints"][0]["scores"]
    assert {
        name: score["role"] for name, score in returned["checkpoints"][-1]["scores"].items()
    } == {
        "fresh": "probe_test",
        "fresh_training": "probe_train",
        "old_0": "train",
    }
    assert returned["events"][0]["deferred_exact"] and returned["events"][0]["success_validated"]
    assert returned["applied_updates"][0]["episode_id"] == old.episode_id
    assert returned["progress"] == dict(
        updates_completed=1, replay_examples_completed=0, next_tick=2
    )
    assert returned["work"]["training_rows_completed"] == 2
    assert returned["work"]["score_rows_returned_by_role"] == dict(
        probe_test=4, probe_train=4, train=4
    )
    assert "fresh_training_gain" in returned["metrics"]
    assert result["work"]["training_rows_attempted"] == 6
    assert replay_budget.replay_examples_completed == 2
    assert work["ggn"] == work["sgd"] == 1
    assert probe.same_continuous_state(owner.snapshot_state(), before)


@pytest.mark.parametrize("role", ["probe_train", "probe_test", "inner_guard", "final_test"])
def test_should_refuse_non_train_return_before_any_fit(role, work):
    with pytest.raises(ValueError, match="old TRAIN packet"):
        run(source(), return_training=replace(episode("train"), role=role))
    assert work["ggn"] == work["sgd"] == 0


def test_should_refuse_undeclared_old_packet_before_any_fit(work):
    with pytest.raises(ValueError, match="exactly one original"):
        run(source(), return_training=episode("train", "unlisted"))
    assert work["ggn"] == work["sgd"] == 0


@pytest.mark.parametrize("zero_velocity", [False, True])
def test_should_require_opt_in_joint_rehearsal_for_bp_return(zero_velocity, work):
    with pytest.raises(ValueError, match="explicit joint rehearsal"):
        probe.run_continuous_probe(
            source(),
            replace(plan(optimizer="sgd"), zero_velocity_control=zero_velocity),
            return_training=episode("train"),
        )
    assert work["ggn"] == work["sgd"] == 0


def test_should_keep_paid_acquisition_and_return_when_readout_fails(work):
    owner = source()
    before = owner.snapshot_state()

    def fail_after_return(readout, phase, guard):
        if phase == "after_return":
            raise RuntimeError("return readout refused")

    result, replay_budget = run(
        owner, return_training=episode("train"), endpoint_observer=fail_after_return
    )
    assert result["complete"] is False
    assert result["probe"]["complete"] is True
    returned = result["return_phase"]
    assert returned["complete"] is False
    assert "return readout refused" in returned["error"]
    assert returned["progress"]["updates_completed"] == 1
    assert len(returned["native_updates"]) == len(returned["applied_updates"]) == 1
    assert returned["work"]["training_rows_completed"] == 2
    assert replay_budget.replay_examples_completed == 2
    assert work["ggn"] == work["sgd"] == 1
    assert probe.same_continuous_state(owner.snapshot_state(), before)
