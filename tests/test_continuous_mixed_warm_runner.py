"""Matched A-only mixed loss through the existing TRAIN runner and fake robot."""

from copy import deepcopy
from dataclasses import asdict
from typing import Any

import numpy as np
import pytest

from scripts import maniskill_continuous_smoke as smoke
from scripts import run_continuous_robot_learning as entry
from src.adapters import continuous_learnability_demo as demo
from src.adapters import numpy_continuous_pc as pc
from src.app.continuous_stream_rehearsal import ContinuousReplayPlan
from src.core import continuous_bc as bc
from src.core.continuous_demonstration import continuous_training_pairs
from src.core.continuous_pc import CONTINUOUS_PC_ENERGY_ID, CONTINUOUS_PC_MIXED_ENERGY_ID
from src.core.pick_cube_action_history import action_history_training_episode
from src.core.pick_cube_taskspace_history import PickCubeTaskSpaceHistoryRecipe
from src.infra import maniskill_continuous as native
from test_bp_binary_gripper_robot_learning import TaskspaceEnvironment, episodes

PC_FAMILIES = ("pc", "neutral-cpc", "active-cpc")


def forbidden(*args, **kwargs):
    pytest.fail("invalid or synthetic mixed request reached unauthorized work")


@pytest.mark.parametrize("family", PC_FAMILIES)
def test_should_charge_only_a_packets_and_serve_the_exact_mixed_pc_owner(
    monkeypatch, tmp_path, family
):
    warm, new = episodes()
    original_inputs = (asdict(warm), asdict(new))
    recipe = PickCubeTaskSpaceHistoryRecipe()
    projected_warm = action_history_training_episode(warm, recipe)
    a_features, a_targets = continuous_training_pairs(projected_warm)
    environment = TaskspaceEnvironment()
    environment.bad_reward = np.array([0.0])
    updates: list[int] = []
    train = pc.NumpyContinuousPCLearner.train_batch_with_work

    def counted(owner, features, targets):
        assert len(updates) < 3
        np.testing.assert_array_equal(features, a_features)
        np.testing.assert_array_equal(targets, a_targets)
        updates.append(len(features))
        return train(owner, features, targets)

    monkeypatch.setattr(pc.NumpyContinuousPCLearner, "train_batch_with_work", counted)
    monkeypatch.setattr(np.linalg, "lstsq", forbidden)
    monkeypatch.setattr(native, "_make_environment", lambda: environment)
    monkeypatch.setattr(smoke, "version", lambda _: "literal-mixed-warm")
    report = entry.run_learning_rollout(
        tmp_path / "warm.json",
        warm,
        new,
        learner_family=family,
        phase_updates=1,
        a_only_control=True,
        action_history_recipe=recipe,
        binary_gripper_axis=3,
    )
    assert report["complete"], report.get("error")
    assert report["training_objective"] == CONTINUOUS_PC_MIXED_ENERGY_ID
    assert report["task_objective"] == bc.MIXED_OBJECTIVE
    training = report["training"]
    assert training["settings"]["training_contexts"] == ["warm"] * 3
    assert training["settings"]["diagnostic_contexts"] == ["warm", "new"]
    assert training["work"]["training_rows_by_context"] == dict(warm=6, new=0)
    assert training["work"]["diagnostic_rows_by_context"] == dict(warm=8, new=12)
    assert training["work"]["fit_calls"] == 0 and updates == [2, 2, 2]
    assert training["work"]["binary_gripper_loss_rows"] == (
        training["work"]["native_event_row_weights"]["energy_returns"] + 20
    )
    for i, (receipt, native_update) in enumerate(
        zip(training["applied_updates"], training["native_updates"], strict=True)
    ):
        assert receipt["episode_id"] == warm.episode_id
        assert receipt["observed_at"] == 2 * i and receipt["applied_at"] == 2 * i + 1
        assert receipt["diagnostic"] == native_update["diagnostic"]
        assert receipt["diagnostic"]["definition"] == CONTINUOUS_PC_MIXED_ENERGY_ID
    for point in training["checkpoints"]:
        for context in ("warm", "new"):
            assert (
                point["contexts"][context]["conditioning"]["conditioning"]["objective_definition"]
                == bc.MIXED_OBJECTIVE
            )
    frozen = report["rollout"]
    assert frozen["source_update_definition"] == CONTINUOUS_PC_MIXED_ENERGY_ID
    assert (frozen["source_updates"], frozen["source_training_rows"]) == (3, 6)
    assert frozen["optimizer_updates"] == 0 and report["candidate_unchanged"] is True
    assert frozen["frozen_state_exact"] is frozen["original_owner_exact"] is True
    assert environment.reset_calls == [17] and environment.close_calls == 1
    assert len(environment.commands) == 2 and (asdict(warm), asdict(new)) == original_inputs

    corrupt = deepcopy(training)
    corrupt["native_updates"][0]["diagnostic"]["definition"] = CONTINUOUS_PC_ENERGY_ID
    with pytest.raises(ValueError, match="native result differs"):
        entry._admit_a_only_history(
            corrupt, projected_warm, 1, family, action_history_recipe=recipe, binary_gripper_axis=3
        )


@pytest.mark.parametrize("fault", ["aba", "no_recipe", "zero_history", "axis", "replay"])
def test_should_refuse_other_mixed_pc_recipes_before_training_or_input_reads(monkeypatch, fault):
    monkeypatch.setattr(demo, "_training_episodes", forbidden)
    options: dict[str, Any] = dict(
        learner_family="pc",
        a_only_control=True,
        action_history_recipe=PickCubeTaskSpaceHistoryRecipe(),
        binary_gripper_axis=3,
    )
    faults: dict[str, dict[str, Any]] = {
        "aba": dict(a_only_control=False),
        "no_recipe": dict(action_history_recipe=None),
        "zero_history": dict(action_history_recipe=PickCubeTaskSpaceHistoryRecipe(mode="zero")),
        "axis": dict(binary_gripper_axis=2),
        "replay": dict(replay_plan=ContinuousReplayPlan(1, 4)),
    }
    options.update(faults[fault])
    with pytest.raises(ValueError, match="mixed PC/CPC"):
        demo.run_continuous_learnability(None, None, **options)


def test_should_dispatch_the_explicit_mixed_a_only_cli(monkeypatch, tmp_path):
    warm, new = episodes()
    calls: list[dict[str, Any]] = []

    def read_teacher(path, seed, **options):
        assert seed in (17, 19)
        return (warm if seed == 17 else new), {}

    def run(output, a, b, **options):
        assert a is warm and b is new
        calls.append(options)
        return {"complete": True}

    monkeypatch.setattr(entry, "_read_readiness_teacher", read_teacher)
    monkeypatch.setattr(entry, "run_learning_rollout", run)
    assert (
        entry.main(
            [
                "--output",
                str(tmp_path / "cli.json"),
                "--warm-teacher",
                "warm.json",
                "--new-teacher",
                "new.json",
                "--learner-family",
                "active-cpc",
                "--binary-gripper",
                "--a-only-control",
                "--taskspace-history",
                "executed",
                "--readiness-teachers",
            ]
        )
        == 0
    )
    assert calls == [
        dict(
            learner_family="active-cpc",
            phase_updates=8,
            visual_observation=False,
            binary_gripper_axis=3,
            a_only_control=True,
            action_history_recipe=PickCubeTaskSpaceHistoryRecipe(),
        )
    ]
