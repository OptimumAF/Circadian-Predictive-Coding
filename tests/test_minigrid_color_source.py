"""Synthetic TRAIN-only A camera checks. No simulator, policy, or optimizer."""

import numpy as np
import pytest

from scripts import minigrid_color_source
from scripts.minigrid_color_source import validate_sources
from src.infra.minigrid_key_door import encode_key_door_observation
from src.core.minigrid_key_door import MISSION


def _frame(step, cue, left):
    # Room coordinates. Project the visible task objects into the egocentric view.
    image = np.zeros((7, 7, 3), dtype=np.uint8)
    heading = (2 if left else 0) if step in (3, 4) else 3
    agent_y = (5, 4, 3, 3, 3, 3, 2, 2, 1)[step]
    cells = {(2, 3): (5, 2, 0), (4, 3): (5, 0, 0), (3, 1): (4, 5, 2)}
    if step == 0:
        cells[2, 5] = (6, 2 if cue == "blue" else 0, 0)
    if step >= 4:
        held = cells.pop((2 if left else 4, 3))
        cells[3, agent_y] = held
    if step == 7:
        cells[3, 1] = (4, 5, 0)
    for (x, y), obj in cells.items():
        if heading == 3:
            if y > agent_y:
                continue
            image[x, 6 + y - agent_y] = obj
        else:
            if (left and x > 3) or (not left and x < 3):
                continue
            image[6 - y if left else y, 6 - abs(x - 3)] = obj
    return encode_key_door_observation(dict(image=image, direction=heading, mission=MISSION))


@pytest.fixture
def warm():
    rows: list[dict] = []
    demos = []
    for cue in ("blue", "red"):
        for controller in ("teacher", "flipped_teacher"):
            success = controller == "teacher"
            left = (cue == "blue") == success
            actions = [2, 2, int(not left), 3, int(left), 2, 5]
            if success:
                actions.extend([2, 2])
            rewards = [0.0] * (len(actions) - 1) + [0.49375 if success else -1.0]
            rows.append(
                dict(
                    episode_id=f"gru-transfer-{len(rows)}",
                    role="train",
                    group="train",
                    stage=0,
                    context="A",
                    controller=controller,
                    cue=cue,
                    actions=actions,
                    rewards=rewards,
                    total_return=sum(rewards),
                    terminated=True,
                    closed=True,
                    truncated=False,
                    environment_steps=len(actions),
                    environment_steps_attempted=len(actions),
                    status="complete",
                    failure_work_may_be_unobserved=False,
                )
            )
            demos.append(
                tuple((_frame(i, cue, left), a, rewards[i]) for i, a in enumerate(actions))
            )
    return rows, tuple(demos)


def test_color_exchange_preserves_both_successes_and_both_penalties(warm):
    rows, demos = warm
    report = validate_sources(rows, demos)
    assert report["permutation"] == [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 10, 11]
    assert len({r["frames_sha256"] for r in report["episodes"]}) == 4
    for row, episode in zip(rows, report["episodes"], strict=True):
        assert episode["match"] == (episode["exchanged_cue"] == episode["exchanged_key"])
        assert episode["match"] == (row["total_return"] > 0)
        assert episode["exchanged_cue"] != row["cue"]
        assert episode["exchanged_key"] != episode["key"]
        assert episode["total_return"] == row["total_return"]
        assert episode["steps"] == len(row["actions"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("context", "B"),
        ("role", "probe_test"),
        ("controller", "teacher"),
        ("group", "online"),
        ("stage", False),
        ("closed", 1),
        ("terminated", False),
        ("truncated", True),
        ("status", "incomplete"),
        ("episode_id", "gru-transfer-2"),
        ("cue", "red"),
        ("environment_steps", 8),
        ("environment_steps_attempted", 8),
        ("failure_work_may_be_unobserved", True),
        ("total_return", 0.0),
    ],
)
def test_invalid_receipt_or_origin_rejected(warm, field, value):
    rows, demos = warm
    rows[1][field] = value
    with pytest.raises(ValueError, match="receipt"):
        validate_sources(rows, demos)


@pytest.mark.parametrize(
    "step,x,y,cell",
    [
        (0, 2, 6, (6, 0, 0)),
        (1, 0, 0, (6, 5, 0)),
        (2, 4, 6, (5, 2, 0)),
        (3, 3, 5, (5, 0, 0)),
        (4, 3, 6, (1, 0, 0)),
        (5, 2, 6, (5, 2, 0)),
        (6, 3, 5, (4, 5, 0)),
        (7, 3, 5, (4, 5, 2)),
        (8, 3, 6, (5, 0, 0)),
    ],
)
def test_rejects_corrupt_task_objects_across_the_whole_sequence(warm, step, x, y, cell):
    rows, demos = warm
    episode = list(demos[0])
    frame, action, reward = episode[step]
    bad = list(frame)
    offset = 3 * (7 * x + y)
    bad[offset : offset + 3] = [
        2 * v / scale - 1 for v, scale in zip(cell, (10, 5, 2), strict=True)
    ]
    episode[step] = (tuple(bad), action, reward)
    with pytest.raises(ValueError, match="cue, key, door"):
        validate_sources(rows, (tuple(episode), *demos[1:]))


def test_rejects_substitution_even_when_actions_and_rewards_are_consistent(warm):
    rows, demos = warm
    with pytest.raises(ValueError):
        validate_sources(rows, (demos[0], demos[1], demos[2], demos[0]))
    with pytest.raises(ValueError):
        validate_sources(rows[:-1], demos[:-1])
    for field, value in (("actions", 7), ("rewards", -0.5)):
        original = rows[1][field][-1]
        rows[1][field][-1] = value
        frame, _, _ = demos[1][-1]
        forged = (*demos[1][:-1], (frame, rows[1]["actions"][-1], rows[1]["rewards"][-1]))
        with pytest.raises(ValueError, match="receipt"):
            validate_sources(rows, (demos[0], forged, *demos[2:]))
        rows[1][field][-1] = original


def test_partial_exchange_that_keeps_the_held_key_fails(warm, monkeypatch):
    monkeypatch.setattr(
        minigrid_color_source, "COLOR_EXCHANGE", (1, 0, 3, 2, 5, 4, 7, 6, 8, 9, 10, 11)
    )
    with pytest.raises(ValueError, match="color exchange"):
        validate_sources(*warm)


@pytest.mark.parametrize("action,reward", [(True, 0.0), (1, 0), (0, 0.0), (1, -1.0)])
def test_trace_must_agree_with_native_action_and_reward_types(warm, action, reward):
    rows, demos = warm
    negative = list(demos[1])
    negative[2] = (negative[2][0], action, reward)
    with pytest.raises(ValueError, match="action or reward"):
        validate_sources(rows, (demos[0], tuple(negative), *demos[2:]))
