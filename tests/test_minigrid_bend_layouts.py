"""Check fixed elbow cells, approach sightlines and routes without a native reset."""

from collections import deque
from dataclasses import asdict, replace

import pytest

from src.core.minigrid_key_door import (
    MiniGridKeyDoorLayout,
    predefined_bend_probe_layouts,
    predefined_bend_train_layouts,
    predefined_exit_probe_layouts,
    predefined_geometry_train_layouts,
)
from src.infra import minigrid_key_door as port

TRAIN = predefined_bend_train_layouts()
PROBES = predefined_bend_probe_layouts()
ROOMS = TRAIN + PROBES


def test_fixed_bends_keep_door_and_key_order_independent_of_walls():
    assert len(TRAIN) == 8 and len(PROBES) == 16
    assert len({r.context for r in ROOMS}) == 24
    for i, room in enumerate(ROOMS):
        name, start, branch = (
            ("bend_train", 6, 5),
            ("bend_long", 7, 5),
            ("bend_deep", 7, 6),
        )[i // 8]
        assert (room.geometry, room.start_row, room.branch_row) == (name, start, branch)
        assert (room.exit_column, room.exit_row) == (1 if i % 8 < 4 else 7, 2 if i % 4 < 2 else 4)
        assert room.swap_keys is bool(i % 2)
        assert room.rotation == 0 and len(room.context) <= 32
        assert room.spacing_role == ("train" if i < 8 else "probe_test")
        assert room.wall_color == ("grey" if i < 8 else "yellow")
        assert tuple(asdict(room)) == (
            "context",
            "rotation",
            "branch_row",
            "swap_keys",
            "wall_color",
        )
        for changes in (
            dict(rotation=1),
            dict(branch_row=room.branch_row + 1),
            dict(swap_keys=not room.swap_keys),
            dict(wall_color="blue"),
        ):
            with pytest.raises(ValueError):
                replace(room, **changes)
    for old in predefined_exit_probe_layouts() + predefined_geometry_train_layouts():
        assert old.exit_row == 1


def test_matching_routes_have_the_same_floor_for_both_exit_rows():
    shapes = set()
    for i in range(0, len(ROOMS), 4):
        group = ROOMS[i : i + 4]
        floors = {frozenset(port._floor_cells(room)) for room in group}
        assert len(floors) == 1
        cells = floors.pop()
        shapes.add(cells)
        room = group[0]
        side = -1 if room.exit_column == 1 else 1
        assert cells == (
            {(4, y) for y in range(3, room.start_row + 1)}
            | {(x, y) for x in (3, 5) for y in range(5, room.branch_row + 1)}
            | {(3, room.start_row), (4 + side, 3)}
            | {(4 + 2 * side, y) for y in (2, 3, 4)}
        )
    assert len(shapes) == 6


def _visible_from_keys(room: MiniGridKeyDoorLayout) -> set[tuple[int, int]]:
    # Native MiniGrid sweeps each row both ways before advancing to the next.
    # Keys transmit sight, walls stop it. The corridor faces north from the keys.
    floor = set(port._floor_cells(room))
    visible = {(4, room.branch_row)}
    for y in range(room.branch_row, 0, -1):
        for direction, columns in ((1, range(1, 7)), (-1, range(7, 1, -1))):
            for x in columns:
                if (x, y) in visible and (x, y) in floor:
                    visible.update(((x + direction, y), (x, y - 1), (x + direction, y - 1)))
    return visible


@pytest.mark.parametrize("room", ROOMS, ids=lambda r: r.context)
def test_north_view_at_key_row_exposes_both_possible_door_positions(room):
    visible = _visible_from_keys(room)
    assert {(room.exit_column, 2), (room.exit_column, 4)} <= visible
    assert (0 if room.exit_column == 1 else 8, room.exit_row) not in visible


def _shortest(room: MiniGridKeyDoorLayout, key: int, blocked: tuple[int, int] | None = None) -> int:
    """Search position, heading, key possession and door state under the native action cap."""
    floor = set(port._floor_cells(room))
    floor.difference_update(((3, room.branch_row), (5, room.branch_row)))
    if blocked is not None:
        floor.discard(blocked)
    door = room.exit_column, room.exit_row
    goal = (0 if room.exit_column == 1 else 8, room.exit_row)
    directions = ((0, -1), (1, 0), (0, 1), (-1, 0))
    queue = deque([((4, room.start_row), 0, False, False, 0)])
    seen = set()
    while queue:
        cell, heading, held, opened, moves = queue.popleft()
        if cell == goal:
            return moves
        state = (cell, heading, held, opened)
        if state in seen or moves >= 16:
            continue
        seen.add(state)
        for turn in (-1, 1):
            queue.append((cell, (heading + turn) % 4, held, opened, moves + 1))
        dx, dy = directions[heading]
        ahead = cell[0] + dx, cell[1] + dy
        if ahead == (key, room.branch_row) and not held:
            queue.append((cell, heading, True, opened, moves + 1))
        if ahead == door and held and not opened:
            queue.append((cell, heading, held, True, moves + 1))
        if (
            ahead in floor
            or (held and ahead == (key, room.branch_row))
            or (opened and ahead in (door, goal))
        ):
            queue.append((ahead, heading, held, opened, moves + 1))
    return -1


@pytest.mark.parametrize("room", ROOMS, ids=lambda r: r.context)
@pytest.mark.parametrize("key", [3, 5])
def test_shortest_route_requires_the_elbow_and_both_horizontal_steps(room, key):
    assert _shortest(room, key) == room.start_row + 9
    side = -1 if room.exit_column == 1 else 1
    for i in (0, 1, 2):
        assert _shortest(room, key, (4 + i * side, 3)) == -1


def test_bend_roles_are_exclusive_before_native_construction(monkeypatch):
    class Admitted(Exception):
        pass

    def stop(owned, cue, maximum):
        assert owned == room and owned is not room
        assert cue == "red" and maximum == 16
        raise Admitted

    monkeypatch.setattr(port, "_make_key_door_environment", stop)
    for room in ROOMS:
        for role in ("train", "probe_train", "probe_test", "final_test"):
            if role == room.spacing_role:
                with pytest.raises(Admitted):
                    port.MiniGridKeyDoor(room, "red", role=role)
            else:
                with pytest.raises(ValueError, match="role"):
                    port.MiniGridKeyDoor(room, "red", role=role)
