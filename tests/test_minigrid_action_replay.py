"""Synthetic action traces for the offline #705 room rules."""

import json
from typing import Any

import pytest

from src.core.minigrid_action_replay import replay_actions

LEFT, RIGHT, FORWARD, PICKUP, DROP, TOGGLE, DONE = range(7)


@pytest.mark.parametrize(
    "context,cue,approach,turn,realign",
    [
        ("A", "blue", 2, LEFT, RIGHT),
        ("A", "red", 2, RIGHT, LEFT),
        ("B", "blue", 1, RIGHT, LEFT),
        ("B", "red", 1, LEFT, RIGHT),
        ("C_train", "blue", 2, RIGHT, LEFT),
        ("C_train", "red", 2, LEFT, RIGHT),
        ("E-blue", "blue", 2, LEFT, RIGHT),
        ("E-red", "red", 2, RIGHT, LEFT),
        ("F-blue", "blue", 3, LEFT, RIGHT),
        ("F-red", "red", 3, RIGHT, LEFT),
    ],
)
def test_canonical_route(context: str, cue: str, approach: int, turn: int, realign: int) -> None:
    actions = [FORWARD] * approach + [turn, PICKUP, realign] + [FORWARD] * (3 - approach)
    actions += [TOGGLE, FORWARD, FORWARD]
    trace = replay_actions(context, cue, actions)

    assert json.loads(json.dumps(trace)) == trace
    assert trace[approach + 1]["carrying"] == cue
    assert trace[approach + 1]["direction"] == ("west" if turn == LEFT else "east")
    assert [step["position"] for step in trace[-3:]] == [[3, 2], [3, 1], [3, 0]]
    assert all(step["door"] == "locked" and not step["terminated"] for step in trace[:-3])
    assert all(step["reward"] == 0.0 and not step["truncated"] for step in trace[:-1])
    assert trace[-1] == {
        "step": 9,
        "action": FORWARD,
        "action_name": "forward",
        "position": [3, 0],
        "direction": "north",
        "carrying": cue,
        "door": "open",
        "reward": 1 - 0.9 * (9 / 16),
        "terminated": True,
        "truncated": False,
    }


def test_drop_relocates_key_and_blocks_motion_until_recovered() -> None:
    actions = [FORWARD, FORWARD, LEFT, PICKUP, RIGHT, DROP, FORWARD, PICKUP, FORWARD]
    trace = replay_actions(
        "A", "blue", actions + [TOGGLE, DROP, TOGGLE, FORWARD, TOGGLE, FORWARD, FORWARD]
    )
    assert trace[5]["carrying"] is None
    assert trace[6]["position"] == [3, 3]
    assert trace[7]["carrying"] == "blue"
    assert trace[10]["carrying"] == "blue"  # An open door still occupies its cell.
    assert trace[11]["door"] == "closed"
    assert trace[12]["position"] == [3, 2]
    assert trace[13]["door"] == "open"
    assert trace[-1]["terminated"] and trace[-1]["truncated"]
    assert trace[-1]["reward"] == 1 - 0.9


def test_wrong_key_penalty_occurs_only_on_locked_door_toggle() -> None:
    wrong = [FORWARD, FORWARD, RIGHT, PICKUP, LEFT, FORWARD, TOGGLE]
    for padding in (0, 9):
        trace = replay_actions("A", "blue", [DONE] * padding + wrong)
        assert all(step["reward"] == 0.0 for step in trace[:-1])
        assert trace[-1]["door"] == "locked"
        assert trace[-1]["reward"] == -1.0
        assert trace[-1]["terminated"] is True
        assert trace[-1]["truncated"] == (padding == 9)


def test_cue_disappears_and_walls_keys_and_locked_door_block_motion() -> None:
    actions = [LEFT, FORWARD, FORWARD, FORWARD, RIGHT, RIGHT, FORWARD, FORWARD, LEFT]
    actions += [FORWARD, FORWARD, LEFT, FORWARD, RIGHT, TOGGLE, FORWARD]
    trace = replay_actions("A", "red", actions)
    assert [step["position"] for step in trace[1:4]] == [[2, 5], [1, 5], [1, 5]]
    assert trace[12]["position"] == [3, 3]
    assert trace[-1]["position"] == [3, 2]
    assert trace[-1]["truncated"] is True
    assert trace[-1]["terminated"] is False
    assert trace[-1]["reward"] == 0.0


@pytest.mark.parametrize(
    "context,cue",
    [
        ("D", "red"),
        ("G_train", "blue"),
        ("E-blue", "red"),
        ("F-red", "blue"),
        ("A", "green"),
        (None, "red"),
        ("B", None),
    ],
)
def test_rejects_unsupported_rooms_and_cues(context: Any, cue: Any) -> None:
    with pytest.raises(ValueError):
        replay_actions(context, cue, [DONE] * 16)


@pytest.mark.parametrize(
    "actions",
    [
        None,
        (),
        [],
        [DONE] * 15,
        [DONE] * 17,
        [True] * 16,
        [1.0] * 16,
        [-1] * 16,
        [7] * 16,
        [FORWARD, FORWARD, LEFT, PICKUP, RIGHT, FORWARD, TOGGLE, FORWARD, FORWARD, DONE],
        [FORWARD, FORWARD, RIGHT, PICKUP, LEFT, FORWARD, TOGGLE, DONE],
    ],
)
def test_rejects_malformed_partial_or_padded_episodes(actions: Any) -> None:
    with pytest.raises(ValueError):
        replay_actions("A", "blue", actions)
