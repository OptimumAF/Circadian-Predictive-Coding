"""One-command Push17 diagnostics through the existing native-shaped fake port."""

from collections import defaultdict
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import pytest

from scripts import push_cube_continuation_study as study
from src.adapters import numpy_continuous_bc as bp
from src.core import continuous_bc as core
from src.core.continuous_demonstration import ContinuousEpisode, ContinuousTransition
from src.core.cube_taskspace_state import (
    CubeTaskSpaceState,
    cube_taskspace_observation,
    cube_taskspace_spec,
)
from src.core.pick_cube_action_history import ActionHistoryState, advance_action_history
from src.infra import maniskill_push_cube as native
from test_push_cube_continuous import FakePushEnvironment
from test_push_frozen_seeds import controlled_bp

TEACHER_ACTION = (0.375, 0.0, 0.0, -1.0)
BP_ACTION = (0.125, 0.0, 0.0, -1.0)
COUNTS: defaultdict[str, int] = defaultdict(int)


def teacher(*, offset=0.0):
    def observation(index, history):
        state = CubeTaskSpaceState(
            bool(index % 2),
            (index * 0.01 + offset, 0.0, 0.1),
            (0.05, 0.0, 0.02),
            (0.3, 0.0, 0.02),
        )
        return cube_taskspace_observation(state, history)

    history = ActionHistoryState()
    rows: list[ContinuousTransition] = []
    for index in range(18):
        before = observation(index, history)
        history = advance_action_history(history, TEACHER_ACTION)
        rows.append(
            ContinuousTransition(
                index,
                before,
                TEACHER_ACTION,
                float(index == 17),
                observation(index + 1, history),
                index == 17,
                False,
            )
        )
    return ContinuousEpisode(
        "push-cube-teacher-17", "push-cube-train-17", "train", cube_taskspace_spec(), tuple(rows)
    )


@pytest.fixture(scope="module", autouse=True)
def fixture_limits():
    yield
    if os.environ.get("PUSH_FIRST_COMMAND_LEDGER"):
        with Path(os.environ["PUSH_FIRST_COMMAND_LEDGER"]).open("x", encoding="utf8") as output:
            json.dump(dict(COUNTS), output, sort_keys=True)
    assert COUNTS["factory"] <= 10 and COUNTS["close_attempts"] <= 10
    assert COUNTS["control_attempts"] <= 16 and COUNTS["prediction_calls"] <= 20


@pytest.fixture
def boundary(monkeypatch):
    environment = FakePushEnvironment(COUNTS, horizon=2, terminated=False, truncated=True)

    def forbidden(*args, **kwargs):
        pytest.fail(
            "literal Push intervention admitted model initialization, training or arithmetic"
        )

    def factory():
        COUNTS["factory"] += 1
        assert COUNTS["factory"] <= 10
        return environment

    def prediction(owner, features):
        COUNTS["prediction_calls"] += 1
        assert COUNTS["prediction_calls"] <= 20
        assert features.shape == (1, 12)
        return np.asarray([BP_ACTION], dtype=np.float64)

    monkeypatch.setattr(bp.NumpyContinuousBCLearner, "__init__", forbidden)
    monkeypatch.setattr(bp.NumpyContinuousBCLearner, "train_batch", forbidden)
    monkeypatch.setattr(core, "_forward", forbidden)
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    monkeypatch.setattr(native, "_make_environment", factory)
    monkeypatch.setattr(bp.NumpyContinuousBCLearner, "predict", prediction)
    return environment


def test_should_replace_only_the_first_sent_command_and_keep_both_bp_predictions(boundary):
    owner = controlled_bp()
    before = owner.snapshot_state()
    report = study.roll_push(owner, label="fixed-intervention", first_command_from=teacher())

    assert report["complete"] is True, report.get("error")
    assert report["source_unchanged"] is True
    assert study.same_continuous_state(owner.snapshot_state(), before)
    assert report["prediction_returns"] == report["control_returns"] == 2
    assert report["prediction_outputs"][0] == report["prediction_outputs"][1]
    assert [tuple(command[0]) for command in boundary.commands] == [TEACHER_ACTION, BP_ACTION]
    assert report["transitions"][1]["observation"][7:11] == TEACHER_ACTION
    assert report["first_command_intervention"] == dict(
        teacher_episode_id="push-cube-teacher-17",
        reset_checks=2,
        reset_exact=True,
        attempts=1,
        returns=1,
        recorded_reset_exact=True,
        executed_command_exact=True,
        next_grasp_geometry_exact=True,
    )
    assert boundary.close_calls == 1


def test_should_keep_default_commands_and_report_shape(boundary):
    report = study.roll_push(controlled_bp(), label="default")
    assert report["complete"] is True
    assert "first_command_intervention" not in report
    assert [tuple(command[0]) for command in boundary.commands] == [BP_ACTION, BP_ACTION]


@pytest.mark.parametrize("fault", ["seed", "role", "identity", "native_precision", "history"])
def test_should_refuse_invalid_teacher_before_constructing_a_port(boundary, fault):
    value = teacher()
    if fault == "role":
        value = replace(value, role="final_test")
    elif fault == "identity":
        value = replace(value, episode_id="unreleased-teacher")
    elif fault == "native_precision":
        first = replace(value.transitions[0], action=(0.1, 0.0, 0.0, -1.0))
        value = replace(value, transitions=(first, *value.transitions[1:]))
    elif fault == "history":
        first = replace(value.transitions[0], observation=(0.0,) * 11 + (1.0,))
        value = replace(value, transitions=(first, *value.transitions[1:]))
    factories = COUNTS["factory"]
    with pytest.raises(ValueError, match="first command|preceding actually executed|nativefloat32"):
        study.roll_push(
            controlled_bp(),
            label=fault,
            seed=19 if fault == "seed" else 17,
            first_command_from=value,
        )
    assert COUNTS["factory"] == factories
    assert boundary.commands == []


def test_should_close_a_mismatched_reset_without_predicting_or_sending(boundary):
    report = study.roll_push(
        controlled_bp(), label="mismatch", first_command_from=teacher(offset=0.01)
    )
    intervention = report["first_command_intervention"]
    assert report["complete"] is False
    assert report["prediction_attempts"] == report["control_attempts"] == 0
    assert intervention["reset_checks"] == 1 and intervention["reset_exact"] is False
    assert intervention["attempts"] == intervention["returns"] == 0
    assert boundary.close_calls == 1 and boundary.commands == []


def test_should_refuse_a_changed_observation_before_sending_the_teacher_command(
    boundary, monkeypatch
):
    getter = vars(native.ManiSkillPushCubeEpisode)["observation"].fget
    count = 0

    def changed(port):
        nonlocal count
        original = getter(port)
        count += 1
        return original if count == 1 else (1.0, *original[1:])

    monkeypatch.setattr(native.ManiSkillPushCubeEpisode, "observation", property(changed))
    report = study.roll_push(controlled_bp(), label="late-mismatch", first_command_from=teacher())
    intervention = report["first_command_intervention"]
    assert report["complete"] is False and report["prediction_returns"] == 1
    assert intervention["reset_checks"] == 2 and intervention["reset_exact"] is False
    assert report["control_attempts"] == intervention["attempts"] == 0
    assert boundary.close_calls == 1 and boundary.commands == []


def test_should_own_the_command_before_the_predictor_can_change_the_original(boundary, monkeypatch):
    value = teacher()
    predict = bp.NumpyContinuousBCLearner.predict

    def changed(owner, features):
        object.__setattr__(value.transitions[0], "action", BP_ACTION)
        return predict(owner, features)

    monkeypatch.setattr(bp.NumpyContinuousBCLearner, "predict", changed)
    report = study.roll_push(controlled_bp(), label="owned", first_command_from=value)
    assert report["complete"] is True, report.get("error")
    assert [tuple(command[0]) for command in boundary.commands] == [TEACHER_ACTION, BP_ACTION]


@pytest.mark.parametrize("fault", ["lost_native_return", "wrong_returned_command"])
def test_should_keep_partial_intervention_charges_and_close_without_retry(
    boundary, monkeypatch, fault
):
    if fault == "lost_native_return":
        boundary.step_error = RuntimeError("lost native control")
    else:
        step = native.ManiSkillPushCubeEpisode.step

        def changed(port, action):
            return replace(step(port, action), action=BP_ACTION)

        monkeypatch.setattr(native.ManiSkillPushCubeEpisode, "step", changed)
    report = study.roll_push(controlled_bp(), label=fault, first_command_from=teacher())
    intervention = report["first_command_intervention"]
    assert report["complete"] is False and intervention["attempts"] == 1
    expected = int(fault == "wrong_returned_command")
    assert intervention["returns"] == report["control_returns"] == expected
    assert report["work"]["completed_steps"] == expected
    assert report["work"]["possible_failed_physics_steps"] == (1 - expected) * 5
    assert intervention["executed_command_exact"] is (False if expected else None)
    assert len(boundary.commands) == boundary.close_calls == 1
