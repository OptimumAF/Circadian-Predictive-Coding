"""Prove the lateral door first appears after pickup and disappears on the return."""

import sys

import pytest

from scripts import minigrid_combined_probes as combined
from scripts import run_minigrid_turn_transfer as study
from src.core.minigrid_key_door import predefined_post_pickup_probe_layouts
from src.infra import minigrid_key_door as port
from test_minigrid_forward_gate import _blank
from test_minigrid_late_view import _scene
from test_minigrid_length_layouts import _minimum_steps
from test_minigrid_switchback_layouts import _synthetic_grid, _visible

GROUPS = [(n, w, d) for n, w in ((7, 4), (7, 5), (8, 4)) for d in (False, True)]
ROOMS = predefined_post_pickup_probe_layouts()
NORTH = (0, -1)


def test_only_probe_schedule_changes():
    info = study.describe(post_pickup=True)
    base = study.describe(combined=True)
    assert info["study"] == "R4.2-683"
    assert {k for k in info if info[k] != base[k]} == {
        "study",
        "returns",
        "limits",
        "probes",
        "modes",
    }
    assert info["limits"] == dict(base["limits"], steps=237696, resets=9288)
    assert len(ROOMS) == len({room.context for room in ROOMS}) == 48
    assert max(len(r.context.encode()) for r in ROOMS) <= 32
    assert len(info["probes"]) == 6
    assert {pair for batch in info["probes"].values() for pair in batch} == {
        (r.context, cue) for r in ROOMS for cue in ("red", "blue")
    }
    assert {(v["north"], v["width"], v["decoy"]) for v in info["returns"].values()} == set(GROUPS)
    with pytest.raises(ValueError, match="choose one"):
        study.describe(combined=True, post_pickup=True)


def test_wall_pairs_are_matched_except_for_the_lock(monkeypatch):
    _synthetic_grid(monkeypatch)
    lock = sys.modules["minigrid.core.world_object"].Door
    for i, room in enumerate(ROOMS):
        group, variant = divmod(i, 8)
        north, width, decoy = GROUPS[group]
        side = -1 if variant < 4 else 1
        cell = (7 + 4 * side, room.corner_row + 1)
        lane = 7 + width * side
        assert room.post_pickup_probe and not room.is_lateral_probe
        assert room.decoy_cell == (cell if decoy else None)
        assert room.decoy_side == (side if decoy else 0)
        assert room.switch_side == side and room.lateral_steps == width
        assert room.exit_column == lane + (side if variant % 4 < 2 else -side)
        assert room.swap_keys is bool(variant % 2)
        assert room.start_row == room.branch_row + 1 == room.corner_row + 5 == north + 6
        assert room.action_limit == north + width + 14
        assert room.spacing_role == "probe_test"
        with pytest.raises(ValueError, match="role"):
            port.MiniGridKeyDoor(room, "blue", role="train")
        with pytest.raises(ValueError, match="glimpse"):
            port.MiniGridKeyDoor(room, "blue", role="probe_test", glimpse="registered7")
        env = port._make_key_door_environment(room, "blue", room.action_limit)
        assert {pos for pos, obj in env.grid.items() if obj == "goal"} == {
            (2 * room.exit_column - lane, 1)
        }
        if decoy:
            assert type(env.grid[cell]) is lock
            # The solver treats every tagged door as unlockable. Neither key opens grey.
            env.grid[cell] = ("wall", "yellow")
        assert env.grid[cell] == ("wall", "yellow")
        for x in (6, 8):
            key = (x, room.branch_row)
            assert env.grid[key] == ("key", "blue" if (x == 6) ^ room.swap_keys else "red")
            assert _minimum_steps(env, key) == room.action_limit


def test_approach_crossing_and_return_have_disjoint_door_views():
    for room in ROOMS:
        side = room.switch_side
        lane = 7 + side * room.lateral_steps
        cell = (7 + 4 * side, room.corner_row + 1)
        exits = {(lane - 1, 1), (lane + 1, 1)}
        goals = {(lane - 2, 1), (lane + 2, 1)}
        for y in range(room.start_row, room.corner_row - 1, -1):
            assert _visible(room, (7, y), NORTH).isdisjoint(exits | goals | {cell})
        for key in (-1, 1):
            assert _visible(room, (7, room.branch_row), (key, 0)).isdisjoint(exits | goals | {cell})
        for step in range(room.lateral_steps + 1):
            seen = _visible(room, (7 + step * side, room.corner_row), (side, 0))
            assert (cell in seen) == (step <= 4)
            assert seen.isdisjoint(exits | goals)
        for y in range(room.corner_row, 0, -1):
            seen = _visible(room, (lane, y), NORTH)
            assert seen.isdisjoint(goals | {cell})
            assert seen & exits == (exits if y <= 7 else set())


def test_lateral_view_audit_keeps_failed_turns_and_rejects_leakage():
    room = ROOMS[8]
    blank = (_blank(_scene(3)), 2, 0.0)
    decoy = (_scene(3, door=(2, 2)), 2, 0.0)
    trace = (blank,) * 9 + (decoy,)
    row: study.Row = dict(closed=True, turned=True, second=False, reached=False, headings=[0] * 10)
    combined.audit(trace, row, room)
    assert row["door_views"] == [(9, 4)] and "first_visible" not in row
    with pytest.raises(ValueError, match="post-pickup"):
        combined.audit((decoy,) + trace[1:], row, room)
    with pytest.raises(ValueError, match="post-pickup"):
        combined.audit(trace, row, ROOMS[0])
    row["turned"] = False
    combined.audit((blank,) * 10, row, room)
    assert row["door_views"] == []
