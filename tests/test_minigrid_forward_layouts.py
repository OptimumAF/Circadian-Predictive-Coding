"""Exercise forward acquisition layouts on synthetic grids without simulator episodes."""

from dataclasses import replace

import pytest

from src.core.minigrid_key_door import (
    predefined_delay_probe_layouts,
    predefined_forward_probe_layouts,
    predefined_switchback_train_layouts,
)
from src.infra import minigrid_key_door as port
from test_minigrid_length_layouts import _minimum_steps
from test_minigrid_switchback_layouts import _synthetic_grid, _visible

ROOMS = predefined_forward_probe_layouts()
GROUPS = ((7, 2, 0), (7, 2, 6), (10, 4, 0), (12, 2, 0))
NORTH = (0, -1)


def test_forward_rooms_pair_exits_keys_and_mirrors_in_separate_groups():
    prior = predefined_delay_probe_layouts() + predefined_switchback_train_layouts()
    assert len(ROOMS) == len({room.context for room in ROOMS}) == 32
    assert {r.context for r in ROOMS}.isdisjoint(r.context for r in prior)
    assert max(len(room.context.encode()) for room in ROOMS) <= 32
    assert max(room.action_limit for room in ROOMS) == 26
    for index, room in enumerate(ROOMS):
        group, variant = divmod(index, 8)
        north, delay, cost = GROUPS[group]
        side = -1 if variant < 4 else 1
        assert room.geometry == f"switch_r{north}_d{delay}_f{cost}"
        assert room.center_column == 4 and room.switch_side == side and room.lateral_steps == 1
        assert room.exit_row == 1 and room.corner_row == 1 + north
        assert room.branch_row == room.corner_row + 2 and room.start_row == room.branch_row + delay
        assert room.return_cost == cost and room.swap_keys is bool(variant % 2)
        assert room.rotation == 0 and room.spacing_role == "probe_test"
        assert room.wall_color == "yellow" and not room.is_lateral_probe
        assert room.exit_column == 4 + (2 * side if variant % 4 < 2 else 0)
        mirror, opposite, swapped = (ROOMS[index ^ offset] for offset in (4, 2, 1))
        assert room.exit_column + mirror.exit_column == 8
        assert room.exit_column + opposite.exit_column == 2 * (4 + side)
        assert swapped.exit_column == room.exit_column and swapped.swap_keys != room.swap_keys
        assert (
            room.action_limit
            == mirror.action_limit
            == opposite.action_limit
            == swapped.action_limit
        )
        assert set(port._floor_cells(room)) == set(port._floor_cells(opposite))
        with pytest.raises(ValueError, match="fixed layout"):
            replace(room, rotation=1)


def test_forward_rooms_reject_wrong_role_overrun_and_camera_before_allocation(monkeypatch):
    def unexpected():
        pytest.fail("unexpected simulator allocation")

    monkeypatch.setattr(port, "_require_minigrid", unexpected)
    for room in ROOMS:
        for role in ("train", "probe_train", "final_test"):
            with pytest.raises(ValueError, match="role"):
                port.MiniGridKeyDoor(room, "blue", role=role, max_steps=room.action_limit)
        with pytest.raises(ValueError, match="max_steps"):
            port.MiniGridKeyDoor(room, "blue", role="probe_test", max_steps=room.action_limit + 1)
        with pytest.raises(ValueError, match="glimpse"):
            port.MiniGridKeyDoor(room, "blue", role="probe_test", glimpse="registered13")


def test_public_sight_requires_forward_moves_after_second_turn():
    for room in ROOMS:
        lane = room.center_column + room.switch_side
        doors = {(lane - 1, room.exit_row), (lane + 1, room.exit_row)}
        goals = {(lane - 2, room.exit_row), (lane + 2, room.exit_row)}
        for y in range(room.start_row, room.corner_row - 1, -1):
            assert doors.isdisjoint(_visible(room, (room.center_column, y), NORTH))
        for x in (room.center_column, lane):
            assert doors.isdisjoint(_visible(room, (x, room.corner_row), (room.switch_side, 0)))
        for y in range(room.corner_row, room.exit_row - 1, -1):
            seen = _visible(room, (lane, y), NORTH)
            assert seen.isdisjoint(goals)
            assert seen & doors == (doors if y - room.exit_row <= 6 else set())


def test_minimum_action_budget_includes_every_blocked_tile_attempt(monkeypatch):
    _synthetic_grid(monkeypatch)
    monkeypatch.setattr(port, "_return_floor", lambda cost: ("tile", cost))
    for room in ROOMS:
        env = port._make_key_door_environment(room, "red", room.action_limit)
        lane = room.center_column + room.switch_side
        cell = (lane, room.exit_row + 2)
        if room.return_cost:
            # Every route must enter this cell. Solve the unit-cost grid first
            # and add the extra attempts charged once at this bottleneck.
            assert env.grid[cell] == ("tile", room.return_cost)
            with pytest.raises(AssertionError, match="unreachable"):
                _minimum_steps(env, (3, room.branch_row))
            env.grid[cell] = None
        for x in (3, 5):
            key = (x, room.branch_row)
            assert env.grid[key] == ("key", "blue" if (x == 3) ^ room.swap_keys else "red")
            assert _minimum_steps(env, key) + max(room.return_cost - 1, 0) == room.action_limit
