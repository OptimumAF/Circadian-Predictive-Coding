"""Probe-only corridor lengths, shortest paths and camera evidence on synthetic grids."""

from collections import deque
from dataclasses import replace

import numpy as np
import pytest

from src.adapters.minigrid_exit_switchback import split_route, switch_view
from src.core.minigrid_key_door import (
    MISSION,
    MiniGridKeyDoorLayout,
    predefined_bend_probe_layouts,
    predefined_length_probe_layouts,
    predefined_switchback_probe_layouts,
)
from src.infra import minigrid_key_door as port
from test_minigrid_switchback_layouts import _synthetic_grid, _visible

ROOMS = predefined_length_probe_layouts()
LENGTHS = ((4, 2, 2), (10, 2, 2), (1, 4, 2), (10, 4, 2))


def test_fixed_lengths_pair_both_door_positions_with_both_key_orders():
    assert len(ROOMS) == len({room.context for room in ROOMS}) == 80
    assert max(len(room.context.encode()) for room in ROOMS) <= 32
    for i, room in enumerate(ROOMS):
        group, variant = divmod(i, 8)
        delay, stem, north = (LENGTHS * 2 + ((1, 2, 3), (1, 2, 4)))[group]
        side = -1 if variant < 4 else 1
        assert room.geometry.startswith("bend_" if group < 4 else "switch_")
        assert room.switch_side == (0 if group < 4 else side)
        if group < 4:
            assert room.exit_column == 4 + 3 * side
            assert room.exit_row == (2 if variant % 4 < 2 else 4)
        else:
            assert room.exit_column == (4 + 2 * side if variant % 4 < 2 else 4)
            assert room.exit_row == 1
        assert room.start_row - room.branch_row == delay
        assert room.branch_row - room.corner_row == stem
        assert room.corner_row == 1 + north
        assert room.action_limit == 12 + delay + stem + north - 2
        assert room.swap_keys is bool(variant % 2) and room.wall_color == "yellow"
        assert room.rotation == 0 and room.spacing_role == "probe_test"
        for change in (
            dict(rotation=1),
            dict(branch_row=room.branch_row + 1),
            dict(swap_keys=not room.swap_keys),
        ):
            with pytest.raises(ValueError):
                replace(room, **change)
    for old in predefined_bend_probe_layouts() + predefined_switchback_probe_layouts(0):
        assert old.action_limit == 16 and old.corner_row == 3


def test_probe_role_and_room_limit_are_checked_before_simulator_import(monkeypatch):
    class Admitted(Exception):
        pass

    def stop(owned, cue, maximum):
        assert owned == room and owned is not room
        assert cue == "blue" and maximum == room.action_limit
        raise Admitted

    monkeypatch.setattr(port, "_make_key_door_environment", stop)
    for room in ROOMS:
        for role in ("train", "probe_train", "final_test"):
            with pytest.raises(ValueError, match="role"):
                port.MiniGridKeyDoor(room, "blue", role=role, max_steps=room.action_limit)
        with pytest.raises(ValueError, match="max_steps"):
            port.MiniGridKeyDoor(room, "blue", role="probe_test", max_steps=room.action_limit + 1)
        with pytest.raises(Admitted):
            port.MiniGridKeyDoor(room, "blue", role="probe_test", max_steps=room.action_limit)


def test_factory_checks_layout_limit_before_import(monkeypatch):
    def unexpected():
        pytest.fail("constructed simulator for an invalid limit")

    monkeypatch.setattr(port, "_require_minigrid", unexpected)
    for room in ROOMS + predefined_bend_probe_layouts() + predefined_switchback_probe_layouts(0):
        for maximum in (False, 0, room.action_limit + 1):
            with pytest.raises(ValueError, match="max_steps"):
                port._make_key_door_environment(room, "red", maximum)


def _key_view(room: MiniGridKeyDoorLayout):
    """Project visible cells from the key row onto the existing 7-by-7 public sensor."""
    visible = _visible(room, (4, room.branch_row), (0, -1))
    floor = set(port._floor_cells(room))
    image = np.zeros((7, 7, 3), dtype=np.uint8)
    for column, row in visible:
        pixel = column - 1, 6 + row - room.branch_row
        if (column, row) == (room.exit_column, room.exit_row):
            image[pixel] = (4, 5, 2)
        elif (column, row) in ((3, room.branch_row), (5, room.branch_row)):
            image[pixel] = (5, 2 * int((column == 3) ^ room.swap_keys), 0)
        elif (column, row) in floor:
            image[pixel] = (1, 0, 0)
        else:
            image[pixel] = (2, 4, 0)
    frame = port.encode_key_door_observation(dict(image=image, direction=3, mission=MISSION))
    return split_route(switch_view(frame), 3)


def test_exit_pairs_share_the_same_floor_and_public_view_after_separation():
    for i in range(0, len(ROOMS), 4):
        group = ROOMS[i : i + 4]
        assert len({frozenset(port._floor_cells(room)) for room in group}) == 1
        for j, room in enumerate(group):
            side = room.switch_side or (-1 if room.exit_column == 1 else 1)
            visible = _visible(room, (4, room.branch_row), (0, -1))
            if room.switch_side:
                assert {(4, 1), (4 + 2 * side, 1)} <= visible
                assert {(4 - side, 1), (4 + 3 * side, 1)}.isdisjoint(visible)
            else:
                assert {(room.exit_column, 2), (room.exit_column, 4)} <= visible
            frame, bits, context = _key_view(room)
            channel = 4 * int(bool(room.switch_side)) + 2 * int(side > 0) + j // 2
            assert sum(bits) == bits[channel] == 1
            paired, other, facing = _key_view(group[j ^ 2])
            assert (frame, context) == (paired, facing)
            assert other[channel ^ 1] == 1


def test_neither_goal_leaks_the_answer_before_the_exit_choice():
    # A goal behind a masked door would leak the answer even with the glimpse removed.
    for room in ROOMS[::4]:
        side = room.switch_side or (-1 if room.exit_column == 1 else 1)
        north = (0, -1)
        lateral = (side, 0)
        corner = room.corner_row
        path = [((4, y), north) for y in range(room.start_row, corner - 1, -1)]
        path.extend(((4, room.branch_row), (x, 0)) for x in (-1, 1))
        if room.switch_side:
            path.extend([((4, corner), lateral), ((4 + side, corner), lateral)])
            path.extend(((4 + side, y), north) for y in range(corner, 0, -1))
            goals = {(4 - side, 1), (4 + 3 * side, 1)}
        else:
            path.extend(((4 + i * side, corner), lateral) for i in range(3))
            goals = {(4 + 4 * side, 2), (4 + 4 * side, 4)}
        for position, heading in path:
            assert goals.isdisjoint(_visible(room, position, heading))


def _minimum_steps(env, key):
    """Find the first goal state using unit-cost turns, pickup, unlock and forward moves."""
    free = {cell for cell, obj in env.grid.items() if obj is None}
    free.add(env._cue_position)
    door = next(cell for cell, obj in env.grid.items() if getattr(obj, "tag", None) == "door")
    goal = next(cell for cell, obj in env.grid.items() if obj == "goal")
    directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
    pending = deque([(env.agent_pos, env.agent_dir, False, False, 0)])
    visited = set()
    while pending:
        cell, heading, held, opened, cost = pending.popleft()
        if cell == goal:
            return cost
        state = cell, heading, held, opened
        if state in visited:
            continue
        visited.add(state)
        for turn in (-1, 1):
            pending.append((cell, (heading + turn) % 4, held, opened, cost + 1))
        dx, dy = directions[heading]
        front = cell[0] + dx, cell[1] + dy
        if front == key and not held:
            pending.append((cell, heading, True, opened, cost + 1))
        if front == door and held and not opened:
            pending.append((cell, heading, held, True, cost + 1))
        if front in free or (held and front == key) or (opened and front in (door, goal)):
            pending.append((front, heading, held, opened, cost + 1))
    raise AssertionError("unreachable goal")


def test_grid_placement_and_minimum_native_action_count_for_either_key(monkeypatch):
    _synthetic_grid(monkeypatch)
    for room in ROOMS:
        env = port._make_key_door_environment(room, "red", room.action_limit)
        assert env.grid.size == (9, room.start_row + 2)
        assert env.agent_pos == (4, room.start_row) and env.agent_dir == 3
        assert env.grid[3, room.start_row] == ("cue", "red")
        assert env.grid[room.exit_column, room.exit_row].tag == "door"
        for x in (3, 5):
            key = (x, room.branch_row)
            assert env.grid[key] == ("key", "blue" if (x == 3) ^ room.swap_keys else "red")
            assert _minimum_steps(env, key) == room.action_limit
