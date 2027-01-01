"""Check early switchback views and route limits using synthetic grids only."""

from dataclasses import FrozenInstanceError, replace

import pytest

from src.core.minigrid_key_door import (
    predefined_early_probe_layouts,
    predefined_lateral_probe_layouts,
)
from src.infra import minigrid_key_door as port
from test_minigrid_length_layouts import _minimum_steps
from test_minigrid_switchback_layouts import _synthetic_grid, _visible

ROOMS = predefined_early_probe_layouts()
NORTH = (0, -1)


def test_early_probes_fill_only_the_missing_two_step_switchback_delays():
    previous = predefined_lateral_probe_layouts()
    assert len(previous) == 64
    assert len(ROOMS) == len({room.context for room in ROOMS}) == 32
    assert {r.context for r in ROOMS}.isdisjoint(r.context for r in previous)
    assert max(len(room.context.encode()) for room in ROOMS) <= 32
    for index, room in enumerate(ROOMS):
        group, variant = divmod(index, 8)
        delay = group + 2
        side = -1 if variant < 4 else 1
        assert room.geometry == f"switch_w2_d{delay}"
        assert room.is_lateral_probe and room.center_column == 7 and room.lateral_steps == 2
        assert room.switch_side == side and room.corner_row == 3
        assert room.branch_row == 5 and room.start_row == 5 + delay
        assert room.exit_row == 1 and room.exit_column == 7 + side * (3 if variant % 4 < 2 else 1)
        assert room.swap_keys is bool(variant % 2) and room.wall_color == "yellow"
        assert room.rotation == room.return_cost == 0 and room.spacing_role == "probe_test"
        assert room.action_limit == 15 + delay
        with pytest.raises(FrozenInstanceError):
            setattr(room, "rotation", 1)
        for change in (dict(rotation=1), dict(branch_row=6), dict(swap_keys=not room.swap_keys)):
            with pytest.raises(ValueError):
                replace(room, **change)


def test_early_probes_reject_other_roles_and_excess_actions_before_allocation(monkeypatch):
    def unexpected():
        pytest.fail("unexpected simulator allocation")

    monkeypatch.setattr(port, "_require_minigrid", unexpected)
    for room in ROOMS:
        for role in ("train", "probe_train", "final_test"):
            with pytest.raises(ValueError, match="role"):
                port.MiniGridKeyDoor(room, "blue", role=role, max_steps=room.action_limit)
        with pytest.raises(ValueError, match="max_steps"):
            port.MiniGridKeyDoor(room, "blue", role="probe_test", max_steps=room.action_limit + 1)


def test_both_exit_candidates_visible_before_keys_with_goals_hidden():
    for i, room in enumerate(ROOMS):
        opposite = ROOMS[i ^ 2]
        assert set(port._floor_cells(room)) == set(port._floor_cells(opposite))
        lane = 7 + 2 * room.switch_side
        doors = {(lane - 1, 1), (lane + 1, 1)}
        goals = {(lane - 2, 1), (lane + 2, 1)}
        for row in range(room.start_row, room.corner_row - 1, -1):
            seen = _visible(room, (7, row), NORTH)
            assert seen & doors == (doors if row <= 7 else set())
            assert goals.isdisjoint(seen)


def test_synthetic_grid_has_exact_shortest_budget_for_either_key(monkeypatch):
    _synthetic_grid(monkeypatch)
    for room in ROOMS:
        env = port._make_key_door_environment(room, "red", room.action_limit)
        assert env.grid.size == (15, room.start_row + 2)
        assert env.agent_pos == (7, room.start_row) and env.agent_dir == 3
        assert env.grid[6, room.start_row] == ("cue", "red")
        assert env.grid[room.exit_column, 1].tag == "door"
        for x in (6, 8):
            key = (x, room.branch_row)
            assert env.grid[key] == ("key", "blue" if (x == 6) ^ room.swap_keys else "red")
            assert _minimum_steps(env, key) == room.action_limit
