"""Causal TS17 inputs through the original Push training release reader."""

from dataclasses import asdict

import pytest

from scripts import push_cube_continuation_study as study
from src.core.continuous_demonstration import ContinuousEpisode, ContinuousTransition
from src.core.cube_taskspace_state import (
    CubeTaskSpaceState,
    cube_taskspace_observation,
    cube_taskspace_spec,
)
from src.core.pick_cube_action_history import ActionHistoryState, advance_action_history
from src.core.push_cube_teacher import PushCubeTeacher
from test_push_cube_continuation_study import synthetic_receipt, write_receipt


def receipt():
    data = synthetic_receipt()
    states = tuple(
        CubeTaskSpaceState(False, (-0.06, 0.0, z), (0.0, 0.0, 0.02), (0.4, 0.0, 0.02))
        for z in (0.12,) * 7 + (0.035,) * 11 + (0.7,)
    )
    history = ActionHistoryState()
    rows = []
    for index, (state, following) in enumerate(zip(states[:-1], states[1:], strict=True)):
        before = cube_taskspace_observation(state, history)
        action = (0.125 if index % 2 == 0 else -0.25, 0.0, 0.0, -1.0)
        history = advance_action_history(history, action)
        final = index == 17
        rows.append(
            ContinuousTransition(
                index,
                before,
                action,
                float(final),
                cube_taskspace_observation(following, history),
                final,
                False,
            )
        )
    episode = ContinuousEpisode(
        "push-cube-teacher-17", "push-cube-train-17", "train", cube_taskspace_spec(), tuple(rows)
    )
    data["training_episode"] = asdict(episode)
    data["collection"].update(
        episode=asdict(episode),
        states=[asdict(state) for state in states[:-1]],
        # The fixture's saved labels intentionally carry no phase information.
        decisions=[dict(stage="align", action=row.action) for row in rows],
        transitions=[asdict(row) for row in rows],
        attempted_actions=[row.action for row in rows],
        returned_actions=[row.action for row in rows],
    )
    return data, episode


def forbidden(*args, **kwargs):
    pytest.fail("unreleased phase input or teacher command generation entered projection")


def test_should_project_eighteen_pre_action_rows_without_teacher_stage_or_terminal_input(
    tmp_path, monkeypatch
):
    raw, episode = receipt()
    path = write_receipt(tmp_path, monkeypatch, raw)
    monkeypatch.setattr(PushCubeTeacher, "decide", forbidden)

    inputs, targets = study.read_push_phase_training_pairs(path)

    assert len(inputs) == len(targets) == 18
    assert all(len(row) == 17 for row in inputs)
    assert tuple(row[:12] for row in inputs) == tuple(
        row.observation for row in episode.transitions
    )
    assert targets == tuple(row.action for row in episode.transitions)
    assert tuple(row[7:11] for row in inputs[1:]) == targets[:-1]
    assert tuple(row[12:] for row in inputs) == (
        ((0.0, 1.0, 0.0, 0.0, 0.0),) * 6
        + ((0.0, 0.0, 1.0, 0.0, 0.0),)
        + ((0.0, 0.0, 0.0, 1.0, 0.0),) * 11
    )


@pytest.mark.parametrize("fault", ["hash", "role", "geometry", "returned_action", "seed"])
def test_should_refuse_unreleased_or_mismatched_phase_rows_before_encoding(
    tmp_path, monkeypatch, fault
):
    raw, _ = receipt()
    collection = raw["collection"]
    if fault == "role":
        collection["role"] = "final_test"
    elif fault == "geometry":
        collection["states"][4]["tcp_position"] = (1.0, 0.0, 0.0)
    elif fault == "returned_action":
        collection["returned_actions"][3] = (0.0, 0.0, 0.0, -1.0)
    elif fault == "seed":
        collection["seed"] = collection["metadata"]["seed"] = 19
        for episode in (raw["training_episode"], collection["episode"]):
            episode.update(episode_id="push-cube-teacher-19", context="push-cube-train-19")
    path = write_receipt(tmp_path, monkeypatch, raw)
    if fault == "hash":
        monkeypatch.setattr(study, "PUSH_SHA256", "0" * 64)
    monkeypatch.setattr(study, "push_cube_phase_observation", forbidden)

    with pytest.raises(ValueError):
        study.read_push_phase_training_pairs(path)


def test_should_refuse_a_changed_encoded_prefix_without_returning_a_batch(tmp_path, monkeypatch):
    raw, _ = receipt()
    path = write_receipt(tmp_path, monkeypatch, raw)
    encode = study.push_cube_phase_observation
    calls = 0

    def changed(*args, **kwargs):
        nonlocal calls
        calls += 1
        phase, row = encode(*args, **kwargs)
        return phase, (1.0, *row[1:])

    monkeypatch.setattr(study, "push_cube_phase_observation", changed)
    with pytest.raises(ValueError, match="released TS12 prefix"):
        study.read_push_phase_training_pairs(path)
    assert calls == 1
