"""Literal and fake-port checks for separately identified Pick23 assistance."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from scripts import maniskill_continuous_smoke as smoke
from src.adapters import numpy_continuous_bc as bp
from src.core.cube_taskspace_state import cube_taskspace_spec
from src.core.pick_cube_goal_bound import DEFINITION, bound_held_cube_translation
from src.core.pick_cube_probe_corrections import ProbeCorrectionConsent
from src.core.pick_cube_taskspace_history import PickCubeTaskSpaceHistoryRecipe
from src.infra import maniskill_continuous as native
from test_maniskill_continuous import FakeEnvironment


PROPOSED = (0.8, 0.7, -0.6, -0.7)
RECIPE = PickCubeTaskSpaceHistoryRecipe()


def features(held, goal):
    return (held, 0.0, 0.0, 0.0, *goal, *(0.0,) * 5)


def raw(held):
    observation = np.zeros((1, 42), dtype=np.float64)
    observation[0, 18] = held
    observation[0, 39:42] = (0.03, -0.02, 0.0)
    return observation


def literal_owner():
    owner = object.__new__(bp.NumpyContinuousBCLearner)
    owner._policy = bp.ContinuousBCPolicy(
        cube_taskspace_spec(), hidden_dim=2, binary_gripper_axis=3
    )
    arrays = (np.zeros((12, 2)), np.zeros(2), np.zeros((2, 4)), np.zeros(4))
    owner.restore_state(bp.ContinuousBCSnapshot(owner._policy, arrays, arrays, 0, 0))
    return owner


def test_should_bound_both_cast_directions_and_zero_outward_or_zero_residual_commands():
    action = (0.8, -0.8, 0.4, -0.7)
    assert float(np.float32(0.3)) > 0.3 and float(np.float32(-0.3)) < -0.3
    result = bound_held_cube_translation(features(1.0, (0.3, -0.3, 0.0)), action)
    sent = tuple(float(np.float32(axis)) for axis in result)
    assert 0.0 < sent[0] <= 0.3 and -0.3 <= sent[1] < 0.0
    assert sent[2] == 0.0 and result[3] == action[3]
    assert bound_held_cube_translation(features(1.0, (-0.3, 0.3, 1.5)), action) == (
        0.0,
        0.0,
        0.4,
        -0.7,
    )
    assert bound_held_cube_translation(features(0.0, (-0.3, 0.3, 0.0)), action) == action


def test_should_round_a_tiny_bound_toward_zero_under_strict_numpy_errors():
    with np.errstate(all="raise"):
        action = bound_held_cube_translation(
            features(1.0, (1e-45, -1e-45, 0.0)), (1.0, -1.0, 0.5, 0.75)
        )
    assert action == (0.0, 0.0, 0.0, 0.75)


@pytest.mark.parametrize("bad", ["grasp", "width", "nonfinite", "action"])
def test_should_refuse_invalid_geometry_and_actions(bad):
    observed = features(0.5 if bad == "grasp" else 1.0, (0.3, -0.2, 0.0))
    if bad == "width":
        observed = observed[:-1]
    if bad == "nonfinite":
        observed = features(1.0, (float("nan"), 0.0, 0.0))
    action = (1.1, 0.0, 0.0, 0.0) if bad == "action" else PROPOSED
    with pytest.raises(ValueError):
        bound_held_cube_translation(observed, action)


class HeldEnvironment(FakeEnvironment):
    def __init__(self, fault):
        super().__init__(steps=3)
        self.reset_observation = raw(0.0)
        self.fault = fault

    def step(self, command):
        _, _, terminated, truncated, info = super().step(command)
        count = len(self.commands)
        if self.fault == "step" and count == 2:
            raise RuntimeError("literal second control failure")
        return raw(float(count == 1)), np.asarray([float(count == 3)]), terminated, truncated, info


@pytest.mark.parametrize("variant", ["default", "assisted", "step", "returned"])
def test_should_preserve_default_and_join_only_returned_assisted_actions(
    variant, monkeypatch, tmp_path
):
    owner = literal_owner()
    before, owners = owner.snapshot_state(), owner._full_source_owners()
    environment = HeldEnvironment(variant)
    monkeypatch.setattr(native, "_make_environment", lambda: environment)
    monkeypatch.setattr(smoke, "version", lambda _: "literal-software-only")
    inputs = []

    def predict(_owner, values):
        inputs.append(tuple(float(axis) for axis in values[0]))
        return np.asarray([PROPOSED], dtype=np.float64)

    monkeypatch.setattr(bp.NumpyContinuousBCLearner, "predict", predict)
    if variant == "returned":
        original = native.ManiSkillPickCubeEpisode.step

        def replaced(port, action):
            record = original(port, action)
            return replace(record, action=(0.0,) * 4) if record.step == 1 else record

        monkeypatch.setattr(native.ManiSkillPickCubeEpisode, "step", replaced)
    options: dict[str, Any] = {} if variant == "default" else {"held_cube_goal_bound": True}
    result = smoke.run_frozen_rollout(
        tmp_path / "pick.json",
        learner=owner,
        probe_train_seed=23,
        action_history_recipe=RECIPE,
        **options,
    )
    owner._require_full_source(before, owners)
    report = result.report
    assert result.corrections is None
    assert report["optimizer_updates"] == 0 and environment.close_calls == 1
    assert environment.reset_calls == [23]
    nominal = tuple(float(np.float32(axis)) for axis in PROPOSED)
    if variant == "default":
        assert report["complete"] is True
        assert report["policy"] == "frozen_continuous_bc"
        assert "held_cube_goal_bound" not in report
        assert all(tuple(command[0]) == nominal for command in environment.commands)
        assert inputs[2][7:11] == nominal
        return
    evidence = report["held_cube_goal_bound"]
    assert evidence["definition"] == DEFINITION
    assert report["policy"] == "frozen_continuous_bc_with_held_cube_goal_bound"
    assert evidence["controls"][0]["returned_action"] == nominal
    assert evidence["controls"][0]["held"] is False
    assert evidence["controls"][1]["held"] is True
    assert evidence["controls"][1]["proposed_action"] == PROPOSED
    sent = tuple(float(axis) for axis in environment.commands[1][0])
    assert 0.0 < sent[0] <= 0.03 / 0.1 and sent[1:3] == (0.0, 0.0)
    assert sent[3] == nominal[3]
    if variant == "assisted":
        assert report["complete"] and report["action_history_exact"]
        assert evidence["control_attempts"] == evidence["control_returns"] == 3
        assert evidence["controls"][1]["returned_action"] == sent
        assert evidence["controls"][2]["returned_action"] == nominal
        assert inputs[2][7:11] == sent
    else:
        assert report["complete"] is False
        assert evidence["control_attempts"] == 2
        assert evidence["control_returns"] == (1 if variant == "step" else 2)
        assert evidence["controls"][1]["returned_action"] == (
            None if variant == "step" else (0.0,) * 4
        )
        assert report["action_history"]["work"]["committed_controls"] == 1
        assert len(inputs) == 2


@pytest.mark.parametrize(
    "change",
    [
        {"held_cube_goal_bound": 1},
        {"probe_train_seed": None},
        {"probe_train_seed": None, "probe_test_seed": 24},
        {"guard_seed": 25},
        {"probe_correction_consent": ProbeCorrectionConsent(1)},
        {"corrective_queries": True},
        {"action_history_recipe": PickCubeTaskSpaceHistoryRecipe(mode="zero")},
    ],
)
def test_should_refuse_other_roles_and_mixed_interventions_before_open(
    change, monkeypatch, tmp_path
):
    def forbidden(*_args, **_kwargs):
        pytest.fail("refused assistance reached a native open or prediction")

    monkeypatch.setattr(native, "_make_environment", forbidden)
    monkeypatch.setattr(bp.NumpyContinuousBCLearner, "predict", forbidden)
    options: dict[str, Any] = dict(
        held_cube_goal_bound=True, probe_train_seed=23, action_history_recipe=RECIPE
    )
    options.update(change)
    report = smoke.run_frozen_rollout(
        tmp_path / "refused.json", learner=literal_owner(), **options
    ).report
    assert report["complete"] is False
    assert report["creation_attempts"] == report["prediction_attempts"] == 0
