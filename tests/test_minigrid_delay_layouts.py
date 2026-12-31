"""Check the fixed delay probes and their action budgets without native episodes."""

from dataclasses import replace

import pytest

from src.core.minigrid_key_door import (
    predefined_delay_probe_layouts,
    predefined_lateral_probe_layouts,
    predefined_length_probe_layouts,
    predefined_switchback_train_layouts,
)
from src.infra import minigrid_key_door as port

ROOMS = predefined_delay_probe_layouts()
GROUPS = (
    (6, 1, 0),
    (6, 1, 1),
    (6, 1, 4),
    (6, 1, 6),
    (6, 3, 0),
    (6, 3, 1),
    (6, 3, 4),
    (6, 3, 6),
    (8, 1, 0),
    (8, 3, 0),
)


def test_delay_probes_cross_route_length_cue_timing_and_tile_cost():
    assert len(ROOMS) == len({room.context for room in ROOMS}) == 80
    assert max(len(room.context.encode()) for room in ROOMS) <= 32
    assert max(room.action_limit for room in ROOMS) == 26
    for i, room in enumerate(ROOMS):
        group, variant = divmod(i, 8)
        north, delay, cost = GROUPS[group]
        side = -1 if variant < 4 else 1
        assert room.geometry == f"switch_r{north}_d{delay}_f{cost}"
        assert room.switch_side == side and room.center_column == 4
        assert room.exit_column == (4 + 2 * side if variant % 4 < 2 else 4)
        assert room.exit_row == 1 and room.corner_row == north + 1
        assert room.branch_row == room.corner_row + 2 and room.start_row == room.branch_row + delay
        assert room.lateral_steps == 1 and room.return_cost == cost
        assert room.action_limit == delay + 3 + 2 + 3 + north + max(cost - 1, 0) + 4
        assert room.swap_keys is bool(variant % 2) and room.rotation == 0
        assert room.spacing_role == "probe_test" and room.wall_color == "yellow"
        assert not room.is_lateral_probe
        for change in (dict(rotation=1), dict(branch_row=5), dict(swap_keys=not room.swap_keys)):
            with pytest.raises(ValueError):
                replace(room, **change)
    previous = (
        predefined_switchback_train_layouts()
        + predefined_length_probe_layouts()
        + predefined_lateral_probe_layouts()
    )
    assert {r.context for r in ROOMS}.isdisjoint(r.context for r in previous)
    assert all(room.return_cost == 0 for room in previous)


def test_exit_pairs_share_floor_and_mirrors_preserve_route_and_cost():
    for start in range(0, len(ROOMS), 8):
        group = ROOMS[start : start + 8]
        floors = [set(port._floor_cells(room)) for room in group]
        assert all(cells == floors[0] for cells in floors[:4])
        # Both directions place the public cue in the same alcove at the start.
        cue = (3, group[0].start_row)
        assert all(cue in cells for cells in floors)
        reflected = {(8 - x, y) for x, y in floors[0] - {cue}}
        assert all(cells - {cue} == reflected for cells in floors[4:])
        for i, room in enumerate(group):
            mirror = group[i ^ 4]
            opposite = group[i ^ 2]
            lane = room.center_column + room.switch_side
            assert room.exit_column + mirror.exit_column == 8
            assert room.exit_column + opposite.exit_column == 2 * lane
            assert room.return_cost == mirror.return_cost == opposite.return_cost
            assert room.action_limit == mirror.action_limit == opposite.action_limit
            assert all((lane, y) in floors[i] for y in range(1, room.corner_row + 1))


def test_delay_layouts_enforce_probe_role_and_action_cap_before_allocation(monkeypatch):
    def unexpected():
        pytest.fail("unexpected simulator allocation")

    monkeypatch.setattr(port, "_require_minigrid", unexpected)
    for room in ROOMS:
        for role in ("train", "probe_train", "final_test"):
            with pytest.raises(ValueError, match="role"):
                port.MiniGridKeyDoor(room, "red", role=role, max_steps=room.action_limit)
        with pytest.raises(ValueError, match="max_steps"):
            port.MiniGridKeyDoor(room, "red", role="probe_test", max_steps=room.action_limit + 1)
