"""Check fixed floor plans, public task geometry and role isolation before native reset."""

from dataclasses import asdict, replace

import pytest

from src.core.minigrid_key_door import (
    predefined_exit_probe_layouts,
    predefined_exit_train_layouts,
    predefined_geometry_probe_layouts,
    predefined_geometry_train_layouts,
    predefined_transfer_layouts,
)
from src.infra import minigrid_key_door as port

TRAIN = predefined_geometry_train_layouts()
PROBES = predefined_geometry_probe_layouts()
ROOMS = TRAIN + PROBES


def test_geometry_schedule_pairs_shifts_and_key_orders_without_changing_public_fields():
    assert len(TRAIN) == 4 and len(PROBES) == 12
    prior = (
        predefined_exit_train_layouts()
        + predefined_exit_probe_layouts()
        + predefined_transfer_layouts()
    )
    assert len({r.context for r in ROOMS + prior}) == len(ROOMS) + len(prior)
    for i, room in enumerate(ROOMS):
        shape, start, branch, offset = (
            ("cap", 7, 4, 1),
            ("tee", 7, 3, 1),
            ("flare", 8, 5, 2),
            ("wing", 9, 4, 1),
        )[i // 4]
        assert (room.geometry, room.start_row, room.branch_row) == (shape, start, branch)
        assert room.exit_column == 3 + (-offset if i % 4 < 2 else offset)
        assert room.swap_keys is bool(i % 2)
        assert room.rotation == 0 and len(room.context) <= 32
        assert room.wall_color == ("grey" if i < 4 else "yellow")
        assert room.spacing_role == ("train" if i < 4 else "probe_test")
        assert tuple(asdict(room)) == (
            "context",
            "rotation",
            "branch_row",
            "swap_keys",
            "wall_color",
        )
        for change in (
            dict(rotation=1),
            dict(swap_keys=not room.swap_keys),
            dict(wall_color="blue"),
            dict(branch_row=room.branch_row + 1),
        ):
            with pytest.raises(ValueError):
                replace(room, **change)


def test_physical_footprints_are_distinct_and_never_encode_door_side_or_key_order():
    floors: dict[str, frozenset[tuple[int, int]]] = {}
    for room in ROOMS:
        cells = frozenset(port._floor_cells(room))
        assert floors.setdefault(room.geometry, cells) == cells
        assert all(1 <= x <= 5 and 2 <= y <= room.start_row for x, y in cells)
    assert len(set(floors.values())) == 4
    for old in (
        predefined_exit_train_layouts()
        + predefined_exit_probe_layouts()
        + predefined_transfer_layouts()
    ):
        assert frozenset(port._floor_cells(old)) not in floors.values()
    assert floors["cap"] == {
        (x, y) for x in range(1, 6) for y in range(2, 8) if y > 2 or 2 <= x <= 4
    }
    assert floors["tee"] == {(3, y) for y in range(2, 8)} | {(2, 2), (4, 2), (2, 3), (4, 3), (2, 7)}
    assert {x for x, y in floors["wing"] if y == 2} == {1, 2, 3, 4}
    for name in ("wing", "flare"):
        last = max(y for _, y in floors[name])
        columns = [{x for x, y in floors[name] if y == row} for row in range(2, last + 1)]
        assert len({len(xs) for xs in columns}) >= 3
    assert {x for x, y in floors["flare"] if y == 2} == {1, 2, 3, 4, 5}


@pytest.mark.parametrize("room", ROOMS, ids=lambda r: r.context)
def test_both_keys_have_a_reachable_minimal_route_within_sixteen_actions(room):
    cells = set(port._floor_cells(room))
    assert (2, room.start_row) in cells
    assert {(2, room.branch_row), (4, room.branch_row)} <= cells
    assert {(3, y) for y in range(2, room.start_row + 1)} <= cells
    assert {(x, 2) for x in range(min(room.exit_column, 3), max(room.exit_column, 3) + 1)} <= cells
    # Each shortest route walks to row 2 and over to the door. Facing a key,
    # picking it up and facing forward costs three actions, the two exit
    # turns cost two more, and unlocking and crossing takes three.
    assert room.start_row - 2 + abs(room.exit_column - 3) + 3 + 2 + 3 <= 16


@pytest.mark.parametrize("room", ROOMS, ids=lambda r: r.context)
@pytest.mark.parametrize("cue", ("blue", "red"))
def test_role_and_cue_validation_precedes_native_construction(monkeypatch, room, cue):
    class Admitted(Exception):
        pass

    def stop(owned, supplied, maximum):
        assert owned == room and owned is not room
        assert supplied == cue and maximum == 16
        raise Admitted

    monkeypatch.setattr(port, "_make_key_door_environment", stop)
    for role in ("train", "probe_train", "probe_test", "final_test"):
        if role == room.spacing_role:
            with pytest.raises(Admitted):
                port.MiniGridKeyDoor(room, cue, role=role)
        else:
            with pytest.raises(ValueError, match="role"):
                port.MiniGridKeyDoor(room, cue, role=role)
