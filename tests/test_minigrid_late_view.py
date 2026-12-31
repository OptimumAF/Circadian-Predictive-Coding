"""Verify post-corner visibility and paired histories on synthetic seven-column views."""

import numpy as np
import pytest

from src.adapters.minigrid_exit_bend import split_view
from src.adapters.minigrid_exit_sensor import _pixel
from src.adapters.minigrid_late_view import LateView, split_late
from src.core.minigrid_key_door import (
    MISSION,
    _public_image,
    predefined_bend_train_layouts,
    predefined_lateral_probe_layouts,
    predefined_length_probe_layouts,
    predefined_switchback_train_layouts,
)
from src.infra import minigrid_key_door as port
from test_minigrid_lateral_layouts import _visible_cells

NORTH = (0, -1)
HEADINGS = ((1, 0), (0, 1), (-1, 0), NORTH)
ROOMS = (
    predefined_bend_train_layouts()
    + predefined_switchback_train_layouts()
    + predefined_lateral_probe_layouts()
    + predefined_length_probe_layouts()
)


def _snapshot(room, position, heading, kept=None):
    """Project synthetic cells through MiniGrid's public visibility sweep."""
    seen = _visible_cells(room, position, heading, 7)
    center = room.center_column
    floor = set(port._floor_cells(room))
    side = room.switch_side or (-1 if room.exit_column < center else 1)
    landing = center + side * room.lateral_steps
    goal = (2 * room.exit_column - landing, room.exit_row)
    image = np.zeros((7, 7, 3), dtype=np.uint8)
    for x, y in seen:
        dx, dy = x - position[0], y - position[1]
        a, b = heading
        pixel = 3 + dy * a - dx * b, 6 - dx * a - dy * b
        if (x, y) == (room.exit_column, room.exit_row):
            image[pixel] = (4, 5, 2)
        elif (x, y) == goal:
            image[pixel] = (8, 1, 0)
        elif y == room.branch_row and abs(x - center) == 1 and x != kept:
            image[pixel] = (5, 2 * int((x < center) ^ room.swap_keys), 0)
        elif (x, y) in floor:
            image[pixel] = (1, 0, 0)
        elif not 0 <= x <= 2 * center or not 0 <= y <= room.start_row + 1:
            image[pixel] = (2, 5, 0)
        else:
            image[pixel] = (2, 4 if room.wall_color == "yellow" else 5, 0)
    if kept is not None:
        image[3, 6] = (5, 2 * int((kept < center) ^ room.swap_keys), 0)
    return port.encode_key_door_observation(
        dict(image=image, direction=HEADINGS.index(heading), mission=MISSION)
    )


def _approach(room, key):
    center = room.center_column
    branch = (center, room.branch_row)
    for y in range(room.start_row, room.branch_row - 1, -1):
        yield _snapshot(room, (center, y), NORTH)
    yield _snapshot(room, branch, (key, 0))
    yield _snapshot(room, branch, (key, 0), center + key)
    for y in range(room.branch_row, room.corner_row - 1, -1):
        yield _snapshot(room, (center, y), NORTH, center + key)
    turn = room.switch_side or (-1 if room.exit_column < center else 1)
    for dx in range(room.lateral_steps + 1):
        yield _snapshot(room, (center + turn * dx, room.corner_row), (turn, 0), center + key)
    if room.switch_side:
        for y in range(room.corner_row, room.exit_row - 1, -1):
            yield _snapshot(room, (center + turn * room.lateral_steps, y), NORTH, center + key)


@pytest.mark.parametrize("key", [-1, 1])
def test_only_one_signal_and_identical_central_histories_through_choice(key):
    for i, room in enumerate(ROOMS):
        other = ROOMS[i ^ 2]
        shutter, paired = LateView(), LateView()
        glimpse = room.start_row - room.corner_row + 4
        if room.switch_side:
            glimpse += room.lateral_steps + 1
        count = 0
        for index, (obs, counter) in enumerate(
            zip(_approach(room, key), _approach(other, key), strict=True)
        ):
            frame, bits, context = split_late(shutter(obs), 3)
            center, flipped, facing = split_late(paired(counter), 3)
            assert (frame, context) == (center, facing), (room.context, index)
            assert context == split_view(frame, 3)[2] + 64 * int(
                index >= room.start_row - room.branch_row + 2
            )
            assert not np.any(_public_image(frame)[:, :, 0] == 4)
            if index == glimpse:
                # Relative side is determined here from the held-out geometry only for scoring.
                heading = HEADINGS[round((obs[-1] + 1) * 1.5)]
                if room.switch_side:
                    right = (
                        room.exit_column
                        > room.center_column + room.switch_side * room.lateral_steps
                    )
                else:
                    right = (room.exit_row - room.corner_row) * heading[0] > 0
                assert bits == (float(not right), float(right)), (room.context, index)
                assert bits == flipped[::-1]
                count += 1
            else:
                assert bits == flipped == (0.0, 0.0), (room.context, index)
        assert count == 1


def _scene(heading, *, key=True, door=(2, 4)):
    image = np.zeros((7, 7, 3), dtype=np.uint8)
    image[:, :] = (2, 4, 0)
    image[3, 6] = (5, 2, 0) if key else (1, 0, 0)
    image[door] = (4, 5, 2)
    return port.encode_key_door_observation(dict(image=image, direction=heading, mission=MISSION))


def test_pickup_realignment_straight_frames_and_repeated_turns_cannot_leak_side():
    shutter = LateView()
    for obs in (
        _scene(3, key=False),
        _scene(2, key=False),
        _scene(2),
        _scene(3),
        _scene(3),
        _scene(2, door=(1, 3)),
        _scene(2),
    ):
        assert split_late(shutter(obs), 3)[1] == (0.0, 0.0)
    glimpse = _scene(3, door=(4, 4))
    assert shutter(glimpse) == glimpse
    assert split_late(glimpse, 3)[1] == (0.0, 1.0)
    for obs in (_scene(2), _scene(3), _scene(0), _scene(1)):
        assert split_late(shutter(obs), 3)[1] == (0.0, 0.0)
    front = _scene(2, door=(3, 5))
    assert shutter(front) == front and split_late(front, 3) == (
        front,
        (0.0, 0.0),
        split_view(front, 3)[2] + 64,
    )


def test_release_requires_new_realignment_and_side_contact_is_hidden():
    shutter = LateView()
    for obs in (
        _scene(3, key=False),
        _scene(3),
        _scene(2, key=False),
        _scene(0),
        _scene(3),
        _scene(0, door=(2, 6)),
    ):
        assert split_late(shutter(obs), 3)[1] == (0.0, 0.0)
    assert split_late(shutter(_scene(3)), 3)[1] == (1.0, 0.0)


def test_closed_door_without_a_cover_fails_closed():
    obs = [-1.0] * 147 + [1.0]
    obs[_pixel(4, 5)] = [-0.2, 1.0, 1.0]
    with pytest.raises(ValueError, match="wall"):
        LateView()(tuple(obs))
