"""Validate the matched-transfer room geometry without constructing native episodes."""

from dataclasses import replace

import pytest

from src.core.minigrid_key_door import predefined_transfer_layouts
from src.infra import minigrid_key_door as port


def test_probe_pairs_hold_approach_and_exit_fixed_within_key_order_contrast():
    rooms = predefined_transfer_layouts()
    assert len(rooms) == 14
    expected = [
        (7, 2, False, 3),
        (9, 2, False, 3),
        (5, 5, True, 3),
        (7, 5, True, 3),
        (5, 3, False, 3),
        (5, 3, False, 2),
        (5, 3, False, 4),
    ]
    for i, room in enumerate(rooms):
        assert (
            room.start_row - room.branch_row,
            room.branch_row,
            room.narrow,
            room.exit_column,
        ) == expected[i // 2]
        assert room.swap_keys is bool(i % 2)
        assert room.spacing_role == "probe_test" and room.rotation == 0
        assert room.wall_color == "yellow"
        for changes in (
            dict(rotation=1),
            dict(swap_keys=not room.swap_keys),
            dict(branch_row=room.branch_row + 1),
            dict(wall_color="blue"),
        ):
            with pytest.raises(ValueError):
                replace(room, **changes)


@pytest.mark.parametrize("room", predefined_transfer_layouts(), ids=lambda r: r.context)
def test_valid_route_fits_native_limit_for_both_cues(room):
    floor = set(port._floor_cells(room))
    assert {(3, y) for y in range(2, room.start_row + 1)} <= floor
    assert {(2, room.start_row), (2, room.branch_row), (4, room.branch_row)} <= floor
    if room.narrow:
        assert len(floor) == room.start_row - 1 + 3
    else:
        assert len(floor) == 5 * (room.start_row - 1)
    # Walk up the center line. Turn, pick up either key and turn back.
    # At row 2 an offset exit needs a turn, a lateral step and a return turn.
    # Toggle, enter the door, then reach the goal.
    assert (room.exit_column, 2) in floor
    approach = room.start_row - room.branch_row
    extra = 3 if room.exit_column != 3 else 0
    assert approach + 3 + (room.branch_row - 2) + extra + 3 <= 16


def test_changed_rooms_are_never_training_or_final_rooms(monkeypatch):
    def stop(*args):
        pytest.fail("layout role must be checked before environment construction")

    monkeypatch.setattr(port, "_make_key_door_environment", stop)
    for room in predefined_transfer_layouts():
        for role in ("train", "probe_train", "final_test"):
            with pytest.raises(ValueError, match="role"):
                port.MiniGridKeyDoor(room, "red", role=role)
