"""Synthetic checks of turn membership and TRAIN-only sequence validation."""

from collections import Counter

import pytest

from scripts.minigrid_turn_folds import fold, pattern, split_demos
from src.core.minigrid_key_door import (
    MiniGridKeyDoorLayout,
    predefined_bend_train_layouts,
    predefined_rotated_bend_layouts,
    predefined_switchback_probe_layouts,
    predefined_switchback_train_layouts,
)

# Left far, left near, right far, right near. Each route has two key orders and two cues.
SINGLE = ("LRL", "LLR", "RLR", "RRL")
DOUBLE = ("LRL", "LRR", "RLR", "RLL")
PATHS = ("022120", "022021", "122021", "122120", "021220", "021221", "120221", "120220")


def demo(index):
    # A single synthetic cue pixel suffices to distinguish otherwise identical paths.
    initial = [-1.0] * 148
    initial[:2] = [0.2, -1.0 if index % 2 else -0.2]
    key = (0, 1, 1, 0)[index % 4]
    actions = [2, key, 3, 1 - key, 2, 2, *map(int, PATHS[index // 4]), 5, 2, 2]
    blank = (-1.0,) * 148
    return tuple(
        (blank if i else tuple(initial), action, 0.1 if i == 14 else 0.0)
        for i, action in enumerate(actions)
    )


def test_all_turns_and_mirrors_are_disjoint_across_families_and_physical_rotations():
    train = predefined_bend_train_layouts() + predefined_switchback_train_layouts()
    membership: dict[str, set[str]] = {"alternating": set(), "repeated": set()}
    for i, room in enumerate(train):
        assert pattern(room) == (SINGLE + DOUBLE)[i // 2]
        membership[fold(room)].add(pattern(room))
    assert membership == {"alternating": {"LRL", "RLR"}, "repeated": {"LLR", "RRL", "LRR", "RLL"}}
    for k in range(4):
        for layouts, expected in (
            (predefined_rotated_bend_layouts, SINGLE),
            (predefined_switchback_probe_layouts, DOUBLE),
        ):
            for i, room in enumerate(layouts(k)):
                assert room.spacing_role == "probe_test" and room.rotation == k
                assert room.branch_row == 5 + i // 8 and room.swap_keys == bool(i % 2)
                assert pattern(room) == expected[i % 8 // 2]
                assert pattern(room) in membership[fold(room)]
    with pytest.raises(ValueError, match="bend or switchback"):
        pattern(MiniGridKeyDoorLayout("A"))


def test_groups_preserve_order_and_balance_family_side_key_and_cue():
    demos = tuple(demo(i) for i in range(32))
    groups = split_demos(demos)
    for name, offset in (("alternating", 0), ("repeated", 4)):
        indices = [i for i in range(32) if i % 8 // 4 == offset // 4]
        assert groups[name] == tuple(demos[i] for i in indices)
        assert len(groups[name]) == 16
        assert Counter((i // 16, i % 16 // 8, i % 4 // 2, i % 2) for i in indices) == Counter(
            (family, side, swap, cue)
            for family in range(2)
            for side in range(2)
            for swap in range(2)
            for cue in range(2)
        )


def test_require_ordered_successes_even_when_cue_and_key_swap_cancel():
    demos = tuple(demo(i) for i in range(32))
    assert [a for _, a, _ in demos[0]] == [a for _, a, _ in demos[3]]
    for bad in (demos[:-1], demos[::-1], (demos[3], *demos[1:]), (*demos[16:], *demos[:16])):
        with pytest.raises(ValueError):
            split_demos(bad)


@pytest.mark.parametrize("index", (0, 16))
def test_reject_each_bad_action_or_reward_before_training(index):
    demos = tuple(demo(i) for i in range(32))
    trace = demos[index]
    for i, (obs, action, reward) in enumerate(trace):
        for replacement in (
            (obs, (action + 1) % 7, reward),
            (obs, action, 1.0 - reward if reward == 0 else 0.0),
        ):
            bad = trace[:i] + (replacement,) + trace[i + 1 :]
            with pytest.raises(ValueError):
                split_demos(demos[:index] + (bad,) + demos[index + 1 :])
