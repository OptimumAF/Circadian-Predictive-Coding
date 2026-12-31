"""Synthetic public frames for the variable-delay exit sensor."""

from typing import Any

import pytest

from src.adapters.minigrid_exit_shutter import pooled_preview, shutter
from src.adapters.minigrid_exit_sensor import sense_exit

WALL = (2, 4, 0)
DOOR = (4, 1, 2)
KEY = (5, 2, 0)
Cell = tuple[int, int, int]


def frame(cells: dict[tuple[int, int], Cell], heading: int = 3) -> tuple[float, ...]:
    values = [-1.0] * 147 + [2 * heading / 3 - 1]
    for (x, y), (obj, color, state) in cells.items():
        start = (7 * x + y) * 3
        values[start : start + 3] = [obj / 5 - 1, 2 * color / 5 - 1, float(state - 1)]
    return tuple(values)


@pytest.mark.parametrize("distance", range(3, 7))
def test_only_requested_depth_survives_the_approach(distance):
    for x in (1, 2, 4, 5):
        bearing = (1.0, 0.0) if x < 3 else (0.0, 1.0)
        for depth in range(2, 7):
            y = 6 - depth
            cells = {(3, y): WALL, (x, y): DOOR, (4, 6): KEY, (0, 0): (2, 5, 0)}
            view = frame(cells)
            sensed = shutter(view, view[-1], distance)
            hidden = frame({**cells, (x, y): WALL})
            assert sensed == (view if depth == distance else hidden)
            assert pooled_preview(sensed) == (bearing if depth == distance else (0.0, 0.0))
            assert shutter(view, view[-1], 7) == hidden
            assert shutter(view, view[-1], 2) is view
            assert view == frame(cells)


@pytest.mark.parametrize("initial", range(4))
@pytest.mark.parametrize("turn", [1, 3])
def test_key_turns_mask_the_original_depth_including_the_side_row(initial, turn):
    heading = (initial + turn) % 4
    far, near = (1, 2) if turn == 1 else (5, 4)
    for y in (4, 5, 6):
        cells = {(far, y): DOOR, (near, y): DOOR, (far, 3): WALL, (3, 4): (2, 5, 0), (3, 6): KEY}
        view = frame(cells, heading)
        start = frame({}, initial)[-1]
        for distance in range(3, 8):
            assert shutter(view, start, distance) == frame({**cells, (far, y): WALL}, heading)


def test_preview_can_survive_pickup_only_on_the_aligned_frame_at_the_selected_depth():
    start = frame({})[-1]
    views = [
        frame({(3, 3): WALL, (2, 3): DOOR, (2, 6): KEY}),
        frame({(6, 5): DOOR, (6, 4): WALL, (3, 5): KEY}, 2),
        frame({(6, 5): DOOR, (6, 4): WALL, (3, 6): KEY}, 2),
        frame({(3, 3): WALL, (2, 3): DOOR, (3, 6): KEY}),
        frame({(3, 4): WALL, (2, 4): DOOR, (3, 6): KEY}),
        frame({(3, 5): WALL, (2, 5): DOOR, (4, 5): WALL, (3, 6): KEY}),
    ]
    bearings = [pooled_preview(shutter(view, start, 3)) for view in views]
    assert bearings == [(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
    assert all(pooled_preview(shutter(v, start, 7)) == (0.0, 0.0) for v in views)
    for mode in ("obscured", "ambiguous"):
        assert sense_exit(shutter(views[-1], start, 7), mode) == sense_exit(views[-1], mode)


def test_reverse_view_and_close_doors_pass_through_even_under_stress():
    cells = {(3, 4): WALL, (2, 4): DOOR, (1, 5): DOOR, (5, 6): DOOR}
    rear = frame(cells, 1)
    assert shutter(rear, 1.0, 7) == rear
    assert shutter(frame(cells), 1.0, 7) == frame({**cells, (2, 4): WALL})


def test_pooling_excludes_open_center_nonwall_and_close_door_views():
    cells = {
        (0, 0): DOOR,
        (3, 1): DOOR,
        (3, 3): WALL,
        (4, 3): (4, 1, 0),
        (2, 5): DOOR,
        (6, 6): DOOR,
    }
    assert pooled_preview(frame(cells)) == (0.0, 0.0)
    cells[3, 0] = WALL
    cells[6, 3] = (4, 1, 1)
    assert pooled_preview(frame(cells)) == (1.0, 1.0)
    assert shutter(frame(cells), 1.0, 7) == frame(
        {**cells, (0, 0): WALL, (3, 1): WALL, (6, 3): WALL}
    )


def test_bounds_and_malformed_frames_fail_closed():
    invalid: tuple[Any, ...] = (1, 8, True, 3.0)
    for distance in invalid:
        with pytest.raises(ValueError, match="distance"):
            shutter(frame({}), 1.0, distance)
    for heading in (-1.1, 0.0, float("nan"), 1.1):
        with pytest.raises(ValueError, match="direction"):
            shutter(frame({}), heading, 2)
    with pytest.raises(ValueError, match="148"):
        shutter((), 1.0, 2)
    with pytest.raises(ValueError, match="148"):
        pooled_preview(())
    with pytest.raises(ValueError, match="wall"):
        shutter(frame({(0, 0): DOOR}), 1.0, 7)
