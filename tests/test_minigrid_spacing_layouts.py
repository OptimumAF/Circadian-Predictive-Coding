"""Validate fixed key spacing and role admission before any native environment is built."""

from dataclasses import FrozenInstanceError, asdict, replace

import pytest

from src.core.minigrid_key_door import (
    predefined_distinct_probe_layouts,
    predefined_layouts,
    predefined_probe_layouts,
    predefined_recurring_train_layout,
    predefined_spacing_layouts,
)
from src.infra import minigrid_key_door as port


def test_spacing_is_fixed_and_old_rows_and_serialized_fields_are_preserved():
    rooms = predefined_spacing_layouts()
    assert type(rooms) is tuple
    assert [
        (r.context, r.start_row, r.branch_row, r.swap_keys, r.wall_color, r.spacing_role)
        for r in rooms
    ] == [
        ("short_train", 6, 4, False, "grey", "train"),
        ("long_train", 6, 2, False, "grey", "train"),
        ("middle_probe", 6, 3, True, "yellow", "probe_test"),
        ("far_probe", 7, 2, False, "yellow", "probe_test"),
        ("far_swapped_probe", 7, 2, True, "yellow", "probe_test"),
    ]
    assert all(r.rotation == 0 for r in rooms)
    previous = (
        *predefined_layouts(),
        predefined_recurring_train_layout(),
        *predefined_probe_layouts(),
        *predefined_distinct_probe_layouts(),
    )
    assert all(r.start_row == 5 and r.spacing_role is None for r in previous)
    assert all(
        tuple(asdict(r)) == ("context", "rotation", "branch_row", "swap_keys", "wall_color")
        for r in (*previous, *rooms)
    )
    with pytest.raises(FrozenInstanceError):
        setattr(rooms[0], "start_row", 7)


@pytest.mark.parametrize("layout", predefined_spacing_layouts(), ids=lambda r: r.context)
def test_spacing_rejects_other_geometries_and_non_native_types(layout):
    for change in (
        dict(rotation=1),
        dict(rotation=False),
        dict(branch_row=3 if layout.branch_row != 3 else 4),
        dict(branch_row=float(layout.branch_row)),
        dict(swap_keys=not layout.swap_keys),
        dict(swap_keys=int(layout.swap_keys)),
        dict(wall_color="grey" if layout.wall_color == "yellow" else "yellow"),
    ):
        with pytest.raises(ValueError):
            replace(layout, **change)


@pytest.mark.parametrize("layout", predefined_spacing_layouts(), ids=lambda r: r.context)
@pytest.mark.parametrize("cue", ["blue", "red"])
def test_spacing_admits_both_cues_only_in_its_declared_role(monkeypatch, layout, cue):
    class StopBeforePhysics(Exception):
        pass

    def stop(owned, supplied, maximum):
        assert owned == layout and owned is not layout and supplied == cue and maximum == 16
        raise StopBeforePhysics

    monkeypatch.setattr(port, "_make_key_door_environment", stop)
    for role in ("train", "probe_train", "probe_test", "final_test"):
        if role == layout.spacing_role:
            with pytest.raises(StopBeforePhysics):
                port.MiniGridKeyDoor(layout, cue, role=role)
        else:
            with pytest.raises(ValueError, match="role"):
                port.MiniGridKeyDoor(layout, cue, role=role)


@pytest.mark.parametrize("field", ["start_row", "rotation", "spacing_role"])
def test_spacing_revalidates_owned_inputs_before_physics(monkeypatch, field):
    layout = predefined_spacing_layouts()[0]
    vars(layout)[field] = 1  # Simulate corrupted backing fields or injected metadata.
    monkeypatch.setattr(port, "_make_key_door_environment", lambda *args: pytest.fail("native"))
    with pytest.raises(ValueError):
        port.MiniGridKeyDoor(layout, "blue", role="train")
