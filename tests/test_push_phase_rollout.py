"""Exercise the causal phase input through the existing frozen rollout and fake SDK."""

from collections import defaultdict
from dataclasses import replace
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts import push_cube_continuation_study as study
from src.adapters import numpy_continuous_bc as bp
from src.core import continuous_bc as core
from src.core.push_cube_teacher import PHASE_OBSERVATION_DEFINITION, push_cube_phase_spec
from src.infra import maniskill_push_cube as native
from test_push_cube_continuous import FakePushEnvironment
from test_push_frozen_seeds import controlled_bp


COUNTS: defaultdict[str, int] = defaultdict(int)
COMMAND = (0.123456789, 0.0, -0.5, -1.0)


def phase_owner(*, role="train"):
    owner = controlled_bp()
    owner._policy = replace(owner._policy, spec=push_cube_phase_spec(), training_role=role)
    arrays = (np.zeros((17, 2)), np.zeros(2), np.zeros((2, 4)), np.zeros(4))
    owner._state = bp.ContinuousBCSnapshot(
        owner._policy,
        arrays,
        (arrays[0].copy(), arrays[1].copy(), arrays[2].copy(), arrays[3].copy()),
        40,
        2776,
    )
    return owner


@pytest.fixture(scope="module", autouse=True)
def ledger():
    yield
    if os.environ.get("PUSH_PHASE_ROLLOUT_LEDGER"):
        with Path(os.environ["PUSH_PHASE_ROLLOUT_LEDGER"]).open("x", encoding="utf8") as output:
            json.dump(dict(COUNTS), output, sort_keys=True)
    assert COUNTS["factory"] <= 5 and COUNTS["close_attempts"] <= 5
    assert COUNTS["control_attempts"] <= 10 and COUNTS["prediction_calls"] <= 10


@pytest.fixture
def boundary(monkeypatch):
    environment = FakePushEnvironment(COUNTS, horizon=8, terminated=False, truncated=True)
    captured: list[tuple[float, ...]] = []

    def forbidden(*args, **kwargs):
        pytest.fail("literal phase rollout reached original learner arithmetic or RNG")

    def factory():
        COUNTS["factory"] += 1
        assert COUNTS["factory"] <= 5
        return environment

    def predict(owner, features):
        COUNTS["prediction_calls"] += 1
        assert COUNTS["prediction_calls"] <= 10 and features.shape == (1, 17)
        captured.append(tuple(features[0]))
        return np.asarray([COMMAND], dtype=np.float64)

    packet = environment.packet

    def positioned():
        value = packet()
        poses = value["extra"]["tcp_pose"]
        poses[0, :3] = (-0.01, 0.0, 0.035 if len(environment.commands) >= 7 else 0.12)
        environment.agent.tcp.pose.raw_pose = poses.copy()
        return value

    monkeypatch.setattr(environment, "packet", positioned)
    monkeypatch.setattr(native, "_make_environment", factory)
    monkeypatch.setattr(bp.NumpyContinuousBCLearner, "__init__", forbidden)
    monkeypatch.setattr(bp.NumpyContinuousBCLearner, "train_batch", forbidden)
    monkeypatch.setattr(bp.NumpyContinuousBCLearner, "predict", predict)
    monkeypatch.setattr(core, "_forward", forbidden)
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    return environment, captured


def test_should_use_only_returned_native_commands_and_carry_phase_through_existing_rollout(
    boundary,
):
    environment, captured = boundary
    owner = phase_owner()
    state, birth = owner.snapshot_state(), owner._full_source_owners()
    report = study.roll_push(owner, label="phase-fixed", seed=19, phase_observation=True)

    assert report["complete"] and report["source_unchanged"], report.get("error")
    assert report["phase_observation"] == dict(
        definition=PHASE_OBSERVATION_DEFINITION, stages=["close"] * 6 + ["descend", "push"]
    )
    assert report["prediction_returns"] == report["control_returns"] == 8
    assert environment.reset_seeds == [19] and environment.close_calls == 1
    assert report["episode"]["spec"]["observation_dim"] == 12
    assert not report["final_success"]
    assert captured[0][7:12] == (0.0,) * 5
    assert captured[0][12:] == (0.0, 1.0, 0.0, 0.0, 0.0)
    assert captured[6][12:] == (0.0, 0.0, 1.0, 0.0, 0.0)
    assert captured[7][12:] == (0.0, 0.0, 0.0, 1.0, 0.0)
    rows = report["transitions"]
    for index, (features, row) in enumerate(zip(captured, rows, strict=True)):
        assert features[:12] == row["observation"]
        if index:
            assert features[7:11] == rows[index - 1]["action"]
            assert features[7] != COMMAND[0]
    owner._require_full_source(state, birth)


@pytest.mark.parametrize("fault", ["width", "default", "role", "teacher", "truthy"])
def test_should_refuse_incompatible_phase_admission_before_port(boundary, fault):
    environment, captured = boundary
    owner = (
        controlled_bp()
        if fault == "width"
        else phase_owner(role="probe_train" if fault == "role" else "train")
    )
    options: dict[str, Any] = {"phase_observation": True}
    if fault == "default":
        options.clear()
    elif fault == "teacher":
        options["first_command_from"] = object()
    elif fault == "truthy":
        options["phase_observation"] = 1
    factories = COUNTS["factory"]
    with pytest.raises(ValueError, match="exact TRAIN TS17|exact bool|same-spec"):
        study.roll_push(owner, label=fault, **options)
    assert COUNTS["factory"] == factories and not environment.reset_seeds and not captured


def test_should_refuse_public_state_mismatch_before_prediction(boundary, monkeypatch):
    environment, captured = boundary
    state_getter = vars(native.ManiSkillPushCubeEpisode)["state"].fget

    def changed(port):
        return replace(state_getter(port), tcp_position=(0.0, 1.0, 0.0))

    monkeypatch.setattr(native.ManiSkillPushCubeEpisode, "state", property(changed))
    report = study.roll_push(phase_owner(), label="phase-state", phase_observation=True)

    assert not report["complete"] and "checked TS12 trajectory" in report["error"]
    assert report["prediction_attempts"] == report["control_attempts"] == 0
    assert report["source_unchanged"] and environment.close_calls == 1 and not captured


@pytest.mark.parametrize("fault", ["returned_action", "next_observation"])
def test_should_refuse_untrusted_return_after_retaining_paid_control(boundary, monkeypatch, fault):
    environment, captured = boundary
    step = native.ManiSkillPushCubeEpisode.step

    def changed(port, action):
        row = step(port, action)
        if fault == "returned_action":
            return replace(row, action=(0.375, *row.action[1:]))
        before = row.next_observation
        return replace(row, next_observation=(before[0], before[1] + 0.25, *before[2:]))

    monkeypatch.setattr(native.ManiSkillPushCubeEpisode, "step", changed)
    report = study.roll_push(phase_owner(), label=fault, phase_observation=True)

    assert not report["complete"] and report["source_unchanged"]
    assert report["prediction_returns"] == report["control_returns"] == len(captured) == 1
    assert report["work"]["completed_steps"] == 1 and len(report["transitions"]) == 1
    assert environment.close_calls == 1
    assert (
        "executed history" if fault == "returned_action" else "checked TS12 trajectory"
    ) in report["error"]
