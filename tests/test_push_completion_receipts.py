"""Terminal Push receipt checks with scripted TRAIN ports and literal predictions."""

from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import push_cube_continuation_study as study
from src.core.cube_taskspace_state import cube_taskspace_spec
from src.infra import maniskill_push_cube as native
from test_push_cube_continuous import FakePushEnvironment
from test_push_first_command import BP_ACTION, TEACHER_ACTION, teacher


class LiteralReader:
    """Exercise the runner's identity checks without constructing a learner."""

    def __init__(self, *, phase=False):
        spec = study.push_cube_phase_spec() if phase else cube_taskspace_spec()
        self._policy = SimpleNamespace(spec=spec, training_role="train")
        self._state = object()

    def predict(self, features):
        assert features.shape == (1, self._policy.spec.observation_dim)
        return np.asarray([BP_ACTION], dtype=np.float64)


@pytest.fixture
def scene(monkeypatch):
    env = FakePushEnvironment(defaultdict(int))
    monkeypatch.setattr(native, "_make_environment", lambda: env)
    monkeypatch.setattr(study, "NumpyContinuousBCLearner", LiteralReader)
    monkeypatch.setattr(study, "_snapshot", lambda state, policy: state)
    monkeypatch.setattr(study, "same_continuous_state", lambda before, after: before is after)
    return env


def test_matching_step_returns_and_export_keep_their_original_container_types(scene):
    report = study.roll_push(LiteralReader(), label="prefix", first_command_from=teacher())
    assert report["complete"] is report["source_unchanged"] is True, report["error"]
    assert type(report["transitions"]) is list
    assert type(report["episode"]["transitions"]) is tuple
    assert tuple(report["transitions"]) == report["episode"]["transitions"]
    assert [row["action"] for row in report["transitions"]] == [TEACHER_ACTION, BP_ACTION]
    assert report["first_command_intervention"]["reset_checks"] == 2
    assert report["first_command_intervention"]["returns"] == scene.close_calls == 1


@pytest.mark.parametrize(
    "fault",
    [
        "short",
        "reverse",
        "first",
        "second",
        "reward",
        "flags",
        "context",
        "id",
        "role",
        "cleanup",
        "owner",
    ],
)
def test_mismatched_export_keeps_the_paid_steps_and_cleanup_evidence(scene, monkeypatch, fault):
    owner = LiteralReader()
    original = native.ManiSkillPushCubeEpisode.episode

    def changed(port):
        episode = original(port)
        first, last = episode.transitions
        if fault == "short":
            return replace(episode, transitions=(replace(first, truncated=True),))
        if fault == "reverse":
            object.__setattr__(episode, "transitions", (last, first))
            return episode
        if fault == "context":
            return replace(episode, context="push-cube-train-19")
        if fault == "id":
            return replace(episode, episode_id="foreign")
        if fault == "role":
            return replace(episode, role="probe_train")
        if fault == "owner":
            owner._state = object()
        if fault == "first":
            first = replace(first, action=BP_ACTION)
        elif fault == "second":
            last = replace(last, action=TEACHER_ACTION)
        elif fault == "flags":
            last = replace(last, terminated=False, truncated=True)
        else:
            last = replace(last, reward=1.0)
        return replace(episode, transitions=(first, last))

    if fault == "cleanup":
        close = scene.close

        def lost_close():
            close()
            raise RuntimeError("lost close")

        monkeypatch.setattr(scene, "close", lost_close)

    monkeypatch.setattr(native.ManiSkillPushCubeEpisode, "episode", changed)
    report = study.roll_push(owner, label="prefix", first_command_from=teacher())
    assert report["complete"] is False and report["error"], report
    assert report["episode"] is None
    assert report["prediction_attempts"] == report["prediction_returns"] == 2
    assert report["control_attempts"] == report["control_returns"] == len(scene.commands) == 2
    assert report["work"]["completed_steps"] == 2
    assert [row["action"] for row in report["transitions"]] == [TEACHER_ACTION, BP_ACTION]
    assert report["first_command_intervention"]["attempts"] == 1
    assert report["first_command_intervention"]["returns"] == 1
    assert not report["final_success"] and report["sparse_return"] == 0
    assert scene.close_calls == 1
    assert report["source_unchanged"] is (fault != "owner")
    assert ("state_error" in report) is (fault == "owner")
    assert ("close_error" in report) is (fault == "cleanup")


@pytest.mark.parametrize("phase", [False, True])
def test_unassisted_routes_still_export_the_executed_ts12_rows(scene, phase):
    report = study.roll_push(
        LiteralReader(phase=phase), label="ordinary", seed=19, phase_observation=phase
    )
    assert report["complete"] is True and report["error"] is None, report
    assert report["episode"]["spec"]["observation_dim"] == 12
    assert report["episode"]["context"] == "push-cube-train-19"
    assert "first_command_intervention" not in report
    assert ("phase_observation" in report) is phase
    assert [row["action"] for row in report["transitions"]] == [BP_ACTION, BP_ACTION]
    assert report["control_returns"] == len(scene.commands) == 2
    assert scene.close_calls == 1


@pytest.mark.parametrize("fault", ["list", "boolean_step"])
def test_malformed_native_export_never_gains_authority_by_loose_equality(scene, monkeypatch, fault):
    original = native.ManiSkillPushCubeEpisode.episode

    def changed(port):
        episode = original(port)
        if fault == "list":
            object.__setattr__(episode, "transitions", list(episode.transitions))
        else:
            # Python equality would accept True for the second step's integer 1.
            object.__setattr__(episode.transitions[-1], "step", True)
        return episode

    monkeypatch.setattr(native.ManiSkillPushCubeEpisode, "episode", changed)
    report = study.roll_push(LiteralReader(), label="corrupt", first_command_from=teacher())
    assert report["complete"] is False and report["error"]
    assert report["episode"] is None and report["source_unchanged"] is True
    assert type(report["transitions"][1]["step"]) is int
    assert report["control_returns"] == len(scene.commands) == len(report["transitions"]) == 2
    assert scene.close_calls == 1
