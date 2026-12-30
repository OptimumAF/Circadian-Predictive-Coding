"""Check the six-move probe split before native environment construction."""

from dataclasses import replace

import pytest

from src.core.minigrid_key_door import predefined_color_probe_layouts, predefined_spacing_layouts
from src.infra import minigrid_key_door as port


def test_six_move_pair_is_separate_from_the_original_spacing_curriculum():
    rooms = predefined_color_probe_layouts()
    assert type(rooms) is tuple
    assert [(r.context, r.swap_keys) for r in rooms] == [
        ("six_probe", False),
        ("six_swapped_probe", True),
    ]
    assert all(
        (r.start_row, r.branch_row, r.rotation, r.wall_color, r.spacing_role)
        == (8, 2, 0, "yellow", "probe_test")
        for r in rooms
    )
    assert [(r.context, r.spacing_role) for r in predefined_spacing_layouts()] == [
        ("short_train", "train"),
        ("long_train", "train"),
        ("middle_probe", "probe_test"),
        ("far_probe", "probe_test"),
        ("far_swapped_probe", "probe_test"),
    ]


@pytest.mark.parametrize("layout", predefined_color_probe_layouts(), ids=lambda r: r.context)
def test_six_move_probe_rejects_layout_changes(layout):
    for change in (
        dict(rotation=1),
        dict(branch_row=3),
        dict(swap_keys=not layout.swap_keys),
        dict(wall_color="grey"),
    ):
        with pytest.raises(ValueError):
            replace(layout, **change)


@pytest.mark.parametrize("layout", predefined_color_probe_layouts(), ids=lambda r: r.context)
@pytest.mark.parametrize("cue", ["blue", "red"])
def test_six_move_probe_only_allows_probe_test(monkeypatch, layout, cue):
    class StopBeforePhysics(Exception):
        pass

    def stop(owned, supplied, maximum):
        assert owned == layout and supplied == cue and maximum == 16
        raise StopBeforePhysics

    monkeypatch.setattr(port, "_make_key_door_environment", stop)
    for role in ("train", "probe_train", "final_test"):
        with pytest.raises(ValueError, match="role"):
            port.MiniGridKeyDoor(layout, cue, role=role)
    with pytest.raises(StopBeforePhysics):
        port.MiniGridKeyDoor(layout, cue, role="probe_test")
