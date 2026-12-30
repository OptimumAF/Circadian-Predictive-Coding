"""Synthetic public views for the demonstration teacher and fixed shifted exit split."""

from dataclasses import replace

import pytest

from src.core.minigrid_key_door import (
    CueKeyDoorTeacher,
    MiniGridKeyDoorLayout,
    predefined_exit_probe_layouts,
    predefined_exit_train_layouts,
    predefined_transfer_layouts,
)
from src.infra import minigrid_key_door as port

TRAIN = predefined_exit_train_layouts()
PROBES = predefined_exit_probe_layouts()
ROOMS = TRAIN + PROBES


def frame(*cells: tuple[int, int, int, int, int]) -> tuple[float, ...]:
    """Encode (column, row, object, color, state) in a public 7x7 image."""
    values = [-0.8, -1.0, -1.0] * 49
    for x, y, obj, color, state in cells:
        offset = (7 * x + y) * 3
        values[offset : offset + 3] = [obj / 5 - 1, 2 * color / 5 - 1, float(state - 1)]
    return (*values, 1.0)


def test_exit_rooms_are_fixed_and_separate_from_earlier_transfer_rooms():
    assert len(TRAIN) == 8 and len(PROBES) == 12
    assert len({room.context for room in ROOMS + predefined_transfer_layouts()}) == 34
    expected = [(2, 3, 1), (4, 4, 1), (6, 3, 1), (3, 3, 2), (5, 3, 2)]
    for index, room in enumerate(ROOMS):
        approach, branch, offset = expected[index // 4]
        assert (room.start_row, room.branch_row) == (approach + branch, branch)
        assert room.exit_column == 3 + (-offset if index % 4 < 2 else offset)
        assert len(room.context) <= 32
        assert room.swap_keys is bool(index % 2)
        assert not room.narrow and room.rotation == 0
        assert room.wall_color == ("grey" if index < 8 else "yellow")
        assert room.spacing_role == ("train" if index < 8 else "probe_test")
        assert (room.exit_column, 2) in set(port._floor_cells(room))
        for changes in (
            dict(rotation=1),
            dict(swap_keys=not room.swap_keys),
            dict(branch_row=room.branch_row + 1),
            dict(wall_color="blue"),
        ):
            with pytest.raises(ValueError):
                replace(room, **changes)


def test_exit_roles_are_exclusive_before_construction(monkeypatch):
    class Admitted(Exception):
        pass

    def stop(*args):
        raise Admitted

    monkeypatch.setattr(port, "_make_key_door_environment", stop)
    for room in ROOMS:
        for role in ("train", "probe_train", "probe_test", "final_test"):
            if role == room.spacing_role:
                with pytest.raises(Admitted):
                    port.MiniGridKeyDoor(room, "blue", role=role)
            else:
                with pytest.raises(ValueError, match="role"):
                    port.MiniGridKeyDoor(room, "blue", role=role)


def collect_key(room: MiniGridKeyDoorLayout, cue: int) -> tuple[CueKeyDoorTeacher, list[int]]:
    teacher = CueKeyDoorTeacher()
    approach = room.start_row - room.branch_row
    turn = int((cue == 0) ^ room.swap_keys)
    blue, red = (4, 2) if room.swap_keys else (2, 4)
    actions = [teacher.choose_action(frame((2, 6, 6, cue, 0)))]
    actions.extend(teacher.choose_action(frame()) for _ in range(approach - 1))
    actions.append(teacher.choose_action(frame((blue, 6, 5, 2, 0), (red, 6, 5, 0, 0))))
    actions.append(teacher.choose_action(frame((3, 5, 5, cue, 0))))
    actions.append(teacher.choose_action(frame((3, 6, 5, cue, 0))))
    assert actions == [2] * approach + [turn, 3, 1 - turn]
    return teacher, actions


@pytest.mark.parametrize("room", ROOMS, ids=lambda r: r.context)
@pytest.mark.parametrize("cue", (0, 2))
def test_teacher_follows_public_side_door_then_unlocks_within_native_limit(room, cue):
    teacher, actions = collect_key(room, cue)
    held = (3, 6, 5, cue, 0)
    # From the key row walk forward until the front cell is a wall.
    actions.extend(teacher.choose_action(frame(held)) for _ in range(room.branch_row - 2))
    turn = int(room.exit_column > 3)
    distance = abs(room.exit_column - 3)
    wall = (3, 5, 2, 5, 0)
    actions.append(teacher.choose_action(frame(held, wall, (room.exit_column, 5, 4, 5, 2))))
    # After turning left the door is to the right of the lateral path, and vice versa.
    side = 2 if turn else 4
    for remaining in range(distance, -1, -1):
        actions.append(teacher.choose_action(frame(held, (side, 6 - remaining, 4, 5, 2))))
    actions.append(teacher.choose_action(frame(held, (3, 5, 4, 5, 2))))
    actions.append(teacher.choose_action(frame(held, (3, 5, 4, 5, 0))))
    actions.append(teacher.choose_action(frame(held, (3, 5, 8, 1, 0))))
    assert actions[room.start_row - 2 + 3 :] == [turn] + [2] * distance + [1 - turn, 5, 2, 2]
    assert len(actions) == room.start_row + distance + 6 <= 16


@pytest.mark.parametrize("columns", [(), (2, 4)])
def test_blocked_approach_requires_one_visible_door_after_collection(columns):
    teacher, _ = collect_key(TRAIN[0], 2)
    with pytest.raises(ValueError, match="one visible offset door"):
        teacher.choose_action(frame((3, 5, 2, 5, 0), *((x, 5, 4, 5, 2) for x in columns)))


def test_shifted_door_path_keeps_centered_and_pre_pickup_behavior():
    teacher, _ = collect_key(TRAIN[0], 0)
    assert teacher.choose_action(frame((3, 5, 4, 5, 2))) == 5
    assert teacher.choose_action(frame((3, 5, 4, 5, 0))) == 2
    with pytest.raises(ValueError, match="traversable"):
        CueKeyDoorTeacher().choose_action(frame((2, 6, 6, 2, 0), (3, 5, 2, 5, 0), (2, 5, 4, 5, 2)))
