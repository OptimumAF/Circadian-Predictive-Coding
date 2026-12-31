"""Check orientation, route limits and sightlines on synthetic grids without native resets."""

from collections import deque
from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest

from src.core.minigrid_key_door import (
    MiniGridKeyDoorLayout,
    predefined_bend_probe_layouts,
    predefined_rotated_bend_layouts,
    predefined_switchback_probe_layouts,
    predefined_switchback_train_layouts,
)
from src.infra import minigrid_key_door as port

TRAIN = predefined_switchback_train_layouts()
SWITCHES = tuple(room for turn in range(4) for room in predefined_switchback_probe_layouts(turn))
BENDS = tuple(room for turn in range(4) for room in predefined_rotated_bend_layouts(turn))
ALL = TRAIN + SWITCHES + BENDS


def test_split_contexts_bind_rotation_and_physical_pairing():
    assert predefined_rotated_bend_layouts(0) == predefined_bend_probe_layouts()
    assert (len(TRAIN), len(SWITCHES), len(BENDS)) == (8, 64, 64)
    assert len({room.context for room in ALL}) == len(ALL)
    assert max(len(room.context) for room in ALL) <= 32
    for index, room in enumerate(TRAIN + SWITCHES):
        if index < 8:
            assert (room.geometry, room.start_row, room.branch_row, room.rotation) == (
                "switch_train",
                6,
                5,
                0,
            )
        else:
            rotation, position = divmod(index - 8, 16)
            assert (room.geometry, room.start_row, room.branch_row, room.rotation) == (
                "switch_long" if position < 8 else "switch_deep",
                7,
                5 + position // 8,
                rotation,
            )
        assert room.switch_side == (-1 if index % 8 < 4 else 1)
        assert room.exit_column == (2, 4, 6, 4)[(index % 8) // 2]
        assert room.exit_row == 1 and room.swap_keys is bool(index % 2)
        assert room.wall_color == ("grey" if index < 8 else "yellow")
    for room in ALL:
        for changes in (
            dict(rotation=(room.rotation + 1) % 4),
            dict(branch_row=room.branch_row + 1),
            dict(swap_keys=not room.swap_keys),
            dict(wall_color="blue"),
        ):
            with pytest.raises(ValueError):
                replace(room, **changes)


@pytest.mark.parametrize("rotation", [-1, 4, False, 1.0, "0", None])
def test_rotations_require_bounded_native_integers(rotation):
    for layouts in (predefined_rotated_bend_layouts, predefined_switchback_probe_layouts):
        with pytest.raises(ValueError, match="rotation"):
            layouts(rotation)


def test_roles_are_enforced_before_construction(monkeypatch):
    class Admitted(Exception):
        pass

    def stop(owned, cue, maximum):
        assert owned == room and owned is not room
        assert cue == "red" and maximum == 16
        raise Admitted

    monkeypatch.setattr(port, "_make_key_door_environment", stop)
    for room in ALL:
        assert room.spacing_role == ("train" if room in TRAIN else "probe_test")
        for role in ("train", "probe_train", "probe_test", "final_test"):
            if role == room.spacing_role:
                with pytest.raises(Admitted):
                    port.MiniGridKeyDoor(room, "red", role=role)
            else:
                with pytest.raises(ValueError, match="role"):
                    port.MiniGridKeyDoor(room, "red", role=role)


def _synthetic_grid(monkeypatch):
    """Exercise the actual object placement method using an in-memory grid and object tags."""

    class Grid(dict):
        def __init__(self, width, height):
            super().__init__()
            self.size = (width, height)

        def set(self, x, y, obj):
            assert 0 <= x < self.size[0] and 0 <= y < self.size[1]
            self[x, y] = obj

    class Environment:
        grid: Grid

        def _gen_grid(self, width, height):
            raise AssertionError("expected the task grid generator")

        def __init__(self, *, width, height, **kwargs):
            self._gen_grid(width, height)

        def put_obj(self, obj, x, y):
            self.grid.set(x, y, obj)

    class Door:
        def __init__(self, color, is_open, is_locked):
            assert (color, is_open, is_locked) == ("grey", False, True)
            self.tag = "door"

    monkeypatch.setattr(port, "_require_minigrid", lambda: None)
    for name, module in {
        "minigrid.minigrid_env": SimpleNamespace(MiniGridEnv=Environment),
        "minigrid.core.grid": SimpleNamespace(Grid=Grid),
        "minigrid.core.mission": SimpleNamespace(MissionSpace=lambda **kw: None),
        "minigrid.core.world_object": SimpleNamespace(
            Ball=lambda c: ("cue", c),
            Door=Door,
            Goal=lambda: "goal",
            Key=lambda c: ("key", c),
            Wall=lambda c: ("wall", c),
        ),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_rotations_transform_the_entire_grid_and_heading(monkeypatch):
    _synthetic_grid(monkeypatch)
    for layouts in (predefined_rotated_bend_layouts, predefined_switchback_probe_layouts):
        for turn in range(4):
            for original, room in zip(layouts(0), layouts(turn), strict=True):
                assert original.geometry == room.geometry and room.rotation == turn
                base = port._make_key_door_environment(original, "blue", 16)
                physical = port._make_key_door_environment(room, "blue", 16)
                assert base.grid.size == physical.grid.size == (9, 9)
                assert physical.agent_dir == (3 + turn) % 4
                assert base.agent_pos == (4, 7) and base.grid[3, 7] == ("cue", "blue")
                assert base.grid[3, room.branch_row] == ("key", "red" if room.swap_keys else "blue")
                assert base.grid[5, room.branch_row] == ("key", "blue" if room.swap_keys else "red")
                assert base.grid[room.exit_column, room.exit_row].tag == "door"
                for (x, y), obj in base.grid.items():
                    target = ((x, y), (8 - y, x), (8 - x, 8 - y), (y, 8 - x))[turn]
                    actual = physical.grid[target]
                    assert getattr(obj, "tag", obj) == getattr(actual, "tag", actual)
                    if (x, y) == base.agent_pos:
                        assert target == physical.agent_pos
                    if (x, y) == base._cue_position:
                        assert target == physical._cue_position


def _visible(
    room: MiniGridKeyDoorLayout, position: tuple[int, int], heading: tuple[int, int]
) -> set[tuple[int, int]]:
    """Project a 7x7 view then sweep each row twice. Keys transmit, walls and doors block."""
    floor = set(port._floor_cells(room))
    dx, dy = heading

    def at(x, y):
        return position[0] + dx * (6 - y) - dy * (x - 3), position[1] + dy * (6 - y) + dx * (x - 3)

    visible = {(3, 6)}
    for y in range(6, -1, -1):
        for step, columns in ((1, range(6)), (-1, range(6, 0, -1))):
            for x in columns:
                if (x, y) in visible and at(x, y) in floor:
                    visible.add((x + step, y))
                    if y > 0:
                        visible.update(((x, y - 1), (x + step, y - 1)))
    return {at(x, y) for x, y in visible}


def test_door_pairs_share_wall_shape_and_both_candidate_pixels():
    for i in range(0, len(TRAIN + SWITCHES), 4):
        pair = (TRAIN + SWITCHES)[i : i + 4]
        room = pair[0]
        side = room.switch_side
        cells = (
            {(4, y) for y in range(3, room.start_row + 1)}
            | {(3, room.start_row), (3, room.branch_row), (5, room.branch_row), (4 + side, 3)}
            | {(4 + side, y) for y in (1, 2)}
        )
        for other in pair:
            assert set(port._floor_cells(other)) == cells
            seen = _visible(other, (4, other.branch_row), (0, -1))
            assert {(4, 1), (4 + 2 * side, 1), (4 + side, 3)} <= seen
            assert (4 - side, 1) not in seen and (4 + 3 * side, 1) not in seen


def test_only_remote_doors_can_distinguish_the_matched_routes_before_the_last_choice():
    # A covered door and a wall both stop the visibility sweep. The goal
    # behind it would still reveal the answer if any other line of sight existed.
    for room in TRAIN + predefined_switchback_probe_layouts(0):
        side = room.switch_side
        north = (0, -1)
        lateral = (side, 0)
        route = [((4, y), north) for y in range(room.start_row, 2, -1)]
        route.extend([((4, room.branch_row), (key, 0)) for key in (-1, 1)])
        route.extend(
            [
                ((4, 3), lateral),
                ((4 + side, 3), lateral),
                ((4 + side, 3), north),
                ((4 + side, 2), north),
            ]
        )
        for position, heading in route:
            seen = _visible(room, position, heading)
            assert (4 - side, 1) not in seen and (4 + 3 * side, 1) not in seen
            for x in (4, 4 + 2 * side):
                if (x, 1) in seen:
                    assert abs(position[0] - x) + abs(position[1] - 1) > 1
        decision = _visible(room, (4 + side, 1), north)
        assert {(4, 1), (4 + 2 * side, 1)} <= decision
        assert (4 - side, 1) not in decision and (4 + 3 * side, 1) not in decision


def _distance(env, key, blocked=None):
    """Search native turn, walk, pickup and open costs on the placed synthetic objects."""
    floor = {p for p, obj in env.grid.items() if obj is None}
    floor.add(env._cue_position)
    floor.discard(blocked)
    door = next(p for p, obj in env.grid.items() if getattr(obj, "tag", None) == "door")
    goal = next(p for p, obj in env.grid.items() if obj == "goal")
    directions = ((1, 0), (0, 1), (-1, 0), (0, -1))
    queue = deque([(env.agent_pos, env.agent_dir, False, False, 0)])
    seen = set()
    while queue:
        cell, heading, held, opened, moves = queue.popleft()
        if cell == goal:
            return moves
        state = cell, heading, held, opened
        if state in seen or moves >= 16:
            continue
        seen.add(state)
        for turn in (-1, 1):
            queue.append((cell, (heading + turn) % 4, held, opened, moves + 1))
        dx, dy = directions[heading]
        front = (cell[0] + dx, cell[1] + dy)
        if front == key and not held:
            queue.append((cell, heading, True, opened, moves + 1))
        if front == door and held and not opened:
            queue.append((cell, heading, True, True, moves + 1))
        if front in floor or (front == key and held) or (opened and front in (door, goal)):
            queue.append((front, heading, held, opened, moves + 1))
    return None


@pytest.mark.parametrize(
    "room", TRAIN + predefined_switchback_probe_layouts(0), ids=lambda r: r.context
)
def test_minimum_route_needs_both_bends_and_every_return_leg_cell(monkeypatch, room):
    _synthetic_grid(monkeypatch)
    env = port._make_key_door_environment(room, "red", 16)
    assert env.grid.size == (9, room.start_row + 2)
    side = room.switch_side
    landing = 4 + side
    assert env.grid[room.exit_column, 1].tag == "door"
    assert env.grid[2 * room.exit_column - landing, 1] == "goal"
    for x in (3, 5):
        key = (x, room.branch_row)
        assert _distance(env, key) == room.start_row + 9
        for cell in ((4, 3), (landing, 3), (landing, 2), (landing, 1)):
            assert _distance(env, key, cell) is None
