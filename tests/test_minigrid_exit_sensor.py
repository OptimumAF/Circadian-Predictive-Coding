"""Paired public images isolate the information available to the visual policy."""

import pytest

from src.adapters.minigrid_exit_sensor import preview_features, sense_exit

WALL = (2, 5, 0)
DOOR = (4, 1, 2)
KEY = (5, 2, 0)


def frame(cells: dict[tuple[int, int], tuple[int, int, int]]) -> tuple[float, ...]:
    data = [-1.0] * 147 + [1.0]
    for (x, y), (kind, color, state) in cells.items():
        start = (7 * x + y) * 3
        data[start : start + 3] = [kind / 5 - 1, 2 * color / 5 - 1, float(state - 1)]
    return tuple(data)


@pytest.mark.parametrize("offset", [1, 2, 3])
def test_paired_decisions_alias_while_preserving_other_pixels(offset):
    left, right = (3 - offset, 5), (3 + offset, 5)
    common = {(3, 5): WALL, (3, 6): KEY, (0, 1): (6, 0, 0), (4, 6): DOOR}
    views = [frame({**common, a: DOOR, b: WALL}) for a, b in ((left, right), (right, left))]
    assert views[0] != views[1]
    for view in views:
        assert sense_exit(view, "clear") == view
        assert sense_exit(view, "obscured") == frame({**common, left: WALL, right: WALL})
        assert sense_exit(view, "ambiguous") == frame({**common, left: DOOR, right: DOOR})
        assert sense_exit(view, "no_preview") == sense_exit(view, "obscured")


def test_only_stress_condition_removes_the_preview():
    cells = {(3, 4): WALL, (1, 4): DOOR, (5, 4): WALL, (3, 5): KEY}
    observation = frame(cells)
    for mode in ("clear", "obscured", "ambiguous"):
        assert sense_exit(observation, mode) == observation
        assert preview_features(sense_exit(observation, mode)) == (1.0, 0.0)
    hidden = sense_exit(observation, "no_preview")
    assert hidden == frame({**cells, (1, 4): WALL})
    assert preview_features(hidden) == (0.0, 0.0)


def test_ambiguous_preserves_nonwall_mirrors_and_multiple_doors():
    facing_door = {(3, 5): DOOR, (2, 5): DOOR, (4, 5): WALL}
    for cells in (
        {(3, 5): WALL, (1, 5): DOOR, (5, 5): KEY},
        {(3, 5): WALL, (1, 5): DOOR, (2, 5): DOOR, (5, 5): WALL},
        {(3, 5): WALL, (2, 5): (4, 1, 0), (4, 5): WALL},
        facing_door,
    ):
        assert sense_exit(frame(cells), "ambiguous") == frame(cells)
    assert sense_exit(frame(facing_door), "obscured") == frame(facing_door)


def test_obscured_copies_center_wall_over_all_closed_doors_only():
    cells = {(3, 5): WALL, (2, 5): DOOR, (4, 5): (4, 2, 1), (6, 5): (4, 2, 0)}
    assert sense_exit(frame(cells), "obscured") == frame({**cells, (2, 5): WALL, (4, 5): WALL})


def test_preview_pools_either_side_and_excludes_center_other_rows_and_open_doors():
    cells = {(3, 4): DOOR, (2, 5): DOOR, (4, 4): (4, 1, 0)}
    assert preview_features(frame(cells)) == (0.0, 0.0)
    cells[6, 4] = (4, 2, 1)
    assert preview_features(frame(cells)) == (0.0, 1.0)
    cells[0, 4] = DOOR
    assert preview_features(frame(cells)) == (1.0, 1.0)


def test_sensor_rejects_unknown_modes_and_malformed_public_input():
    with pytest.raises(ValueError, match="mode"):
        sense_exit(frame({}), "unknown")
    with pytest.raises(ValueError, match="148"):
        sense_exit((), "clear")
