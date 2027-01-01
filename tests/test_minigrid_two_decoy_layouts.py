"""Prove both decoy windows and the delayed exit sightline on synthetic switchbacks."""

import sys

import pytest

from src.core.minigrid_key_door import (
    predefined_combined_probe_layouts,
    predefined_post_pickup_probe_layouts,
    predefined_two_decoy_probe_layouts,
)
from src.infra import minigrid_key_door as port
from test_minigrid_length_layouts import _minimum_steps
from test_minigrid_switchback_layouts import _synthetic_grid, _visible

ROOMS = predefined_two_decoy_probe_layouts()
NORTH = (0, -1)


def test_probe_groups_cross_both_decoys_with_exit_mirrors_and_key_orders():
    previous = predefined_combined_probe_layouts() + predefined_post_pickup_probe_layouts()
    assert all(not r.two_decoy_probe and r.crossing_decoy_cell is None for r in previous)
    assert len(ROOMS) == len({r.context for r in ROOMS}) == 48
    assert {r.context for r in ROOMS}.isdisjoint(r.context for r in previous)
    assert max(len(r.context.encode()) for r in ROOMS) <= 32
    for index, room in enumerate(ROOMS):
        group, variant = divmod(index, 8)
        side = -1 if variant < 4 else 1
        early = (0, -1, 1)[group // 2]
        assert room.geometry == f"switch_t_{'nlr'[group // 2]}_{'nd'[group % 2]}"
        assert room.two_decoy_probe and not room.post_pickup_probe and not room.is_lateral_probe
        assert room.decoy_side == early and room.switch_side == side
        assert room.decoy_cell == ((7 + early, 13) if early else None)
        assert room.crossing_decoy_cell == ((7 + 4 * side, 9) if group % 2 else None)
        assert room.center_column == 7 and room.lateral_steps == 4
        assert room.exit_column == 7 + side * (5 if variant % 4 < 2 else 3)
        assert (room.exit_row, room.corner_row, room.branch_row, room.start_row) == (1, 8, 12, 14)
        assert room.swap_keys is bool(variant % 2) and room.action_limit == 26
        assert room.spacing_role == "probe_test"
        for role in ("train", "probe_train", "final_test"):
            with pytest.raises(ValueError, match="role"):
                port.MiniGridKeyDoor(room, "blue", role=role)
        with pytest.raises(ValueError, match="glimpse"):
            port.MiniGridKeyDoor(room, "red", role="probe_test", glimpse="registered7")


def test_only_the_exit_leads_to_a_goal_in_26_actions_for_both_keys(monkeypatch):
    _synthetic_grid(monkeypatch)
    lock = sys.modules["minigrid.core.world_object"].Door
    for room in ROOMS:
        env = port._make_key_door_environment(room, "blue", room.action_limit)
        lane = 7 + 4 * room.switch_side
        assert env.grid.size == (15, 16) and env.agent_pos == (7, 14) and env.agent_dir == 3
        assert env.grid[6, 14] == ("cue", "blue")
        assert {cell for cell, obj in env.grid.items() if obj == "goal"} == {
            (2 * room.exit_column - lane, 1)
        }
        assert env.grid[room.exit_column, 1].tag == "door"
        locks = {cell for cell in (room.decoy_cell, room.crossing_decoy_cell) if cell is not None}
        assert {cell for cell, obj in env.grid.items() if type(obj) is lock} == locks
        for cell in ((6, 13), (8, 13), (lane, 9)):
            if cell in locks:
                # The solver treats tagged doors as unlockable. Grey accepts neither key.
                env.grid[cell] = ("wall", "yellow")
            assert env.grid[cell] == ("wall", "yellow")
        for x in (6, 8):
            key = (x, 12)
            assert env.grid[key] == ("key", "blue" if (x == 6) ^ room.swap_keys else "red")
            assert _minimum_steps(env, key) == 26


def test_both_decoy_windows_end_before_the_true_door_enters_view():
    for room in ROOMS:
        side = room.switch_side
        lane = 7 + 4 * side
        early = {(6, 13), (8, 13)}
        late = (lane, 9)
        exits = {(lane - 1, 1), (lane + 1, 1)}
        goals = {(lane - 2, 1), (lane + 2, 1)}
        for y in range(14, 7, -1):
            seen = _visible(room, (7, y), NORTH)
            if y == 14:
                assert (6, 14) in seen
            if y >= 12:
                assert {(6, 12), (8, 12)} <= seen
            assert seen & early == (early if y > 12 else set())
            assert seen.isdisjoint(exits | goals | {late})
        for key in (-1, 1):
            seen = _visible(room, (7, 12), (key, 0))
            assert (7 + key, 12) in seen
            assert seen & early == {(7 + key, 13)}
            assert seen.isdisjoint(exits | goals | {late})
        for step in range(5):
            seen = _visible(room, (7 + step * side, 8), (side, 0))
            assert late in seen
            assert seen.isdisjoint(early | exits | goals)
        for y in range(8, 0, -1):
            seen = _visible(room, (lane, y), NORTH)
            assert seen.isdisjoint(early | goals | {late})
            assert seen & exits == (exits if y <= 7 else set())
