"""Check public sight lines and shortest routes on synthetic copies of the wider grids."""

from dataclasses import replace

import numpy as np
import pytest

from src.core.minigrid_key_door import (
    MiniGridKeyDoorLayout,
    predefined_bend_probe_layouts,
    predefined_lateral_probe_layouts,
    predefined_length_probe_layouts,
    predefined_switchback_probe_layouts,
)
from src.infra import minigrid_key_door as port
from test_minigrid_length_layouts import _minimum_steps
from test_minigrid_switchback_layouts import _synthetic_grid, _visible

ROOMS = predefined_lateral_probe_layouts()
NORTH = (0, -1)


def test_paired_crossings_have_fixed_geometry_role_and_budget():
    assert len(ROOMS) == len({room.context for room in ROOMS}) == 64
    assert max(len(room.context.encode()) for room in ROOMS) <= 32
    for i, room in enumerate(ROOMS):
        group, variant = divmod(i, 8)
        steps = (3, 5, 2, 5)[group // 2]
        delay = (1, 6)[group % 2]
        side = -1 if variant < 4 else 1
        assert room.geometry.startswith("bend_" if group < 4 else "switch_")
        assert room.switch_side == (0 if group < 4 else side)
        assert room.is_lateral_probe and room.center_column == 7
        assert room.lateral_steps == steps and room.corner_row == 3
        assert room.branch_row == 5 and room.start_row == 5 + delay
        assert room.action_limit == 14 + delay + steps - (2 if group < 4 else 1)
        assert room.swap_keys is bool(variant % 2) and room.wall_color == "yellow"
        assert room.rotation == 0 and room.spacing_role == "probe_test"
        if group < 4:
            assert room.exit_column == 7 + side * (steps + 1)
            assert room.exit_row == (2 if variant % 4 < 2 else 4)
        else:
            assert room.exit_column == 7 + side * (steps + (1 if variant % 4 < 2 else -1))
            assert room.exit_row == 1
        for change in (dict(rotation=1), dict(branch_row=6), dict(swap_keys=not room.swap_keys)):
            with pytest.raises(ValueError):
                replace(room, **change)
    for old in (
        predefined_bend_probe_layouts()
        + predefined_switchback_probe_layouts(0)
        + predefined_length_probe_layouts()
    ):
        assert not old.is_lateral_probe and old.center_column == 4
        assert old.lateral_steps == (1 if old.switch_side else 2)


def test_only_bounded_probe_episodes_can_construct_wider_rooms(monkeypatch):
    def unexpected():
        pytest.fail("unexpected native allocation")

    monkeypatch.setattr(port, "_require_minigrid", unexpected)
    for room in ROOMS:
        for role in ("train", "probe_train", "final_test"):
            with pytest.raises(ValueError, match="role"):
                port.MiniGridKeyDoor(room, "blue", role=role, max_steps=room.action_limit)
        with pytest.raises(ValueError, match="max_steps"):
            port.MiniGridKeyDoor(room, "blue", role="probe_test", max_steps=room.action_limit + 1)


def _visible_cells(
    room: MiniGridKeyDoorLayout,
    position: tuple[int, int],
    heading: tuple[int, int],
    size: int,
) -> set[tuple[int, int]]:
    """Sweep the projected floor twice per row, with opaque walls and locked doors."""
    if size == 7:
        return _visible(room, position, heading)
    floor = set(port._floor_cells(room))
    dx, dy = heading
    last = size - 1

    def at(x, y):
        forward, right = last - y, x - size // 2
        return position[0] + dx * forward - dy * right, position[1] + dy * forward + dx * right

    visible = {(size // 2, last)}
    for y in range(last, -1, -1):
        for step, columns in ((1, range(last)), (-1, range(last, 0, -1))):
            for x in columns:
                if (x, y) in visible and at(x, y) in floor:
                    visible.add((x + step, y))
                    if y:
                        visible.update(((x, y - 1), (x + step, y - 1)))
    return {at(x, y) for x, y in visible}


def _key_image(room: MiniGridKeyDoorLayout, size: int):
    """Construct the public image looking north from the key row on a synthetic grid."""
    center = room.center_column
    position = (center, room.branch_row)
    visible = _visible_cells(room, position, NORTH, size)
    floor = set(port._floor_cells(room))
    image = np.zeros((size, size, 3), dtype=np.uint8)
    for x, y in visible:
        pixel = size // 2 + x - center, size - 1 + y - room.branch_row
        if (x, y) == (room.exit_column, room.exit_row):
            image[pixel] = (4, 5, 2)
        elif y == room.branch_row and abs(x - center) == 1:
            image[pixel] = (5, 2 * int((x < center) ^ room.swap_keys), 0)
        elif (x, y) in floor:
            image[pixel] = (1, 0, 0)
        elif y < 0:
            image[pixel] = (2, 5, 0)
        else:
            image[pixel] = (2, 4, 0)
    return image


def test_key_view_contains_both_exit_candidates_only_when_they_fit():
    for i in range(0, len(ROOMS), 4):
        pair = ROOMS[i : i + 4]
        assert len({frozenset(port._floor_cells(r)) for r in pair}) == 1
        for j, room in enumerate(pair):
            other = pair[j ^ 2]
            candidates = {(r.exit_column, r.exit_row) for r in (room, other)}
            for size in (7, 13):
                visible = _visible_cells(room, (7, 5), NORTH, size)
                exposed = size == 13 or (room.switch_side != 0 and room.lateral_steps == 2)
                assert candidates & visible == (candidates if exposed else set())
                image = _key_image(room, size)
                counterpart = _key_image(other, size)
                assert np.count_nonzero(image[:, :, 0] == 4) == int(exposed)
                assert np.count_nonzero(image != counterpart) == (6 if exposed else 0)


def test_goals_stay_hidden_up_to_the_last_choice():
    for room in ROOMS[::4]:
        side = room.switch_side or (-1 if room.exit_column < 7 else 1)
        crossing = room.lateral_steps
        lane = 7 + side * crossing
        path = [((7, y), NORTH) for y in range(room.start_row, 2, -1)]
        path.extend(((7, 5), (d, 0)) for d in (-1, 1))
        path.extend(((7 + i * side, 3), (side, 0)) for i in range(crossing + 1))
        if room.switch_side:
            path.extend(((lane, row), NORTH) for row in (3, 2, 1))
            goals = {(lane - 2, 1), (lane + 2, 1)}
        else:
            goals = {(lane + 2 * side, row) for row in (2, 4)}
        for position, heading in path:
            assert goals.isdisjoint(_visible_cells(room, position, heading, 7))
        assert goals.isdisjoint(_visible_cells(room, (7, 5), NORTH, 13))


def test_grid_placement_and_shortest_solution_for_both_key_sides(monkeypatch):
    _synthetic_grid(monkeypatch)
    for room in ROOMS:
        env = port._make_key_door_environment(room, "red", room.action_limit)
        assert env.grid.size == (15, room.start_row + 2)
        assert env.agent_pos == (7, room.start_row) and env.agent_dir == 3
        assert env.grid[6, room.start_row] == ("cue", "red")
        assert env.grid[room.exit_column, room.exit_row].tag == "door"
        side = room.switch_side or (-1 if room.exit_column < 7 else 1)
        landing = 7 + room.lateral_steps * side
        assert env.grid[2 * room.exit_column - landing, room.exit_row] == "goal"
        for x in (6, 8):
            key = (x, room.branch_row)
            assert env.grid[key] == ("key", "blue" if (x == 6) ^ room.swap_keys else "red")
            assert _minimum_steps(env, key) == room.action_limit
