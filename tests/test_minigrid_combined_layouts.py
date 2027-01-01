"""Check combined room placement, shortest paths and visibility on synthetic grids."""

from dataclasses import replace
from itertools import product
import sys

import pytest

from src.core.minigrid_key_door import (
    predefined_combined_probe_layouts,
    predefined_early_probe_layouts,
    predefined_forward_probe_layouts,
    predefined_switchback_train_layouts,
)
from src.infra import minigrid_key_door as port
from test_minigrid_length_layouts import _minimum_steps
from test_minigrid_switchback_layouts import _synthetic_grid, _visible

ROOMS = predefined_combined_probe_layouts()
NORTH = (0, -1)


def test_fixed_groups_cross_decoys_with_both_exits_mirrors_and_key_orders():
    prior = (
        predefined_switchback_train_layouts()
        + predefined_early_probe_layouts()
        + predefined_forward_probe_layouts()
    )
    assert len(ROOMS) == len({room.context for room in ROOMS}) == 96
    assert {r.context for r in ROOMS}.isdisjoint(r.context for r in prior)
    assert all(r.decoy_side == 0 for r in prior)
    assert max(len(room.context.encode()) for room in ROOMS) <= 32
    assert max(room.action_limit for room in ROOMS) == 26
    groups = product((7, 9), (3, 4), ((0, "n"), (-1, "l"), (1, "r")))
    for index, (north, delay, (decoy, suffix)) in enumerate(groups):
        for variant, room in enumerate(ROOMS[index * 8 : index * 8 + 8]):
            side = -1 if variant < 4 else 1
            assert room.geometry == f"switch_c{north}_d{delay}_{suffix}"
            assert room.decoy_side == decoy and room.switch_side == side
            assert room.center_column == 7 and room.lateral_steps == 2
            assert room.exit_column == 7 + side * (3 if variant % 4 < 2 else 1)
            assert room.exit_row == 1 and room.corner_row == north + 1
            assert room.branch_row == room.corner_row + 2
            assert room.start_row == room.branch_row + delay
            assert room.swap_keys is bool(variant % 2)
            assert room.action_limit == room.start_row + 10 and room.return_cost == 0
            assert room.spacing_role == "probe_test" and not room.is_lateral_probe
            assert room.rotation == 0 and room.wall_color == "yellow"
            with pytest.raises(ValueError, match="fixed layout"):
                replace(room, swap_keys=not room.swap_keys)
            with pytest.raises(ValueError, match="branch_row"):
                replace(room, branch_row=room.branch_row + 1)


def test_role_camera_and_budget_are_checked_before_allocation(monkeypatch):
    class Admitted(Exception):
        pass

    def stop(owned, cue, maximum):
        assert owned == room and cue == "red" and maximum == room.action_limit
        raise Admitted

    monkeypatch.setattr(port, "_make_key_door_environment", stop)
    for room in ROOMS:
        for role in ("train", "probe_train", "final_test"):
            with pytest.raises(ValueError, match="role"):
                port.MiniGridKeyDoor(room, "red", role=role, max_steps=room.action_limit)
        for camera in ("registered7", "registered13"):
            with pytest.raises(ValueError, match="glimpse"):
                port.MiniGridKeyDoor(room, "red", role="probe_test", glimpse=camera)
        with pytest.raises(ValueError, match="max_steps"):
            port.MiniGridKeyDoor(room, "red", role="probe_test", max_steps=room.action_limit + 1)

        with pytest.raises(Admitted):
            port.MiniGridKeyDoor(room, "red", role="probe_test", max_steps=room.action_limit)


def test_pre_key_door_is_visible_early_and_exit_only_after_forward_travel():
    for room in ROOMS:
        lane = 7 + 2 * room.switch_side
        exits = {(lane - 1, 1), (lane + 1, 1)}
        goals = {(lane - 2, 1), (lane + 2, 1)}
        sockets = {(6, room.branch_row + 1), (8, room.branch_row + 1)}
        for y in range(room.start_row, room.corner_row - 1, -1):
            seen = _visible(room, (7, y), NORTH)
            assert seen & sockets == (sockets if y > room.branch_row else set())
            assert seen.isdisjoint(exits | goals)
        for side in (-1, 1):
            assert _visible(room, (7, room.branch_row), (side, 0)).isdisjoint(exits | goals)
        for step in range(3):
            position = (7 + step * room.switch_side, room.corner_row)
            assert _visible(room, position, (room.switch_side, 0)).isdisjoint(exits | goals)
        for y in range(room.corner_row, 0, -1):
            seen = _visible(room, (lane, y), NORTH)
            assert seen.isdisjoint(goals | sockets)
            assert seen & exits == (exits if y <= 7 else set())


def test_only_the_task_door_has_a_goal_and_both_keys_fit_the_budget(monkeypatch):
    _synthetic_grid(monkeypatch)
    native_door = sys.modules["minigrid.core.world_object"].Door
    for room in ROOMS:
        env = port._make_key_door_environment(room, "blue", room.action_limit)
        assert env.grid.size == (15, room.start_row + 2)
        assert env.agent_pos == (7, room.start_row) and env.agent_dir == 3
        assert env.grid[6, room.start_row] == ("cue", "blue")
        lane = 7 + 2 * room.switch_side
        goal = (2 * room.exit_column - lane, 1)
        assert {cell for cell, obj in env.grid.items() if obj == "goal"} == {goal}
        assert env.grid[room.exit_column, 1].tag == "door"
        assert type(env.grid[room.exit_column, 1]) is not native_door
        for side in (-1, 1):
            cell = (7 + side, room.branch_row + 1)
            if side == room.decoy_side:
                # The synthetic base Door constructor checks grey, closed and locked.
                assert type(env.grid[cell]) is native_door
                assert env.grid[7 + 2 * side, room.branch_row + 1] == ("wall", "yellow")
                # The route solver treats the one tagged door as unlockable.
                env.grid[cell] = ("wall", "yellow")
            else:
                assert env.grid[cell] == ("wall", "yellow")
        for x in (6, 8):
            key = (x, room.branch_row)
            assert env.grid[key] == ("key", "blue" if (x == 6) ^ room.swap_keys else "red")
            assert _minimum_steps(env, key) == room.action_limit
