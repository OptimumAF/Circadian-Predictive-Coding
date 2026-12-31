"""Check delay accounting and study boundaries without native resets."""

from hashlib import sha256
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import minigrid_delay_probes as delays
from scripts import run_minigrid_turn_transfer as study
from src.core.minigrid_key_door import MISSION, predefined_delay_probe_layouts
from src.infra import minigrid_key_door as port
from test_minigrid_switchback_layouts import _synthetic_grid

ROOMS = predefined_delay_probe_layouts()


def test_frozen_study_replaces_old_probes_and_counts_all_actions(monkeypatch):
    info = study.describe(exit_delay=True)
    old = study.describe(cycle_keys=True)
    assert info["study"] == "R4.2-669"
    for key in ("train", "partitions", "reference", "control_reference", "seeds", "heads"):
        assert info[key] == old[key]
    assert info["limits"] == dict(old["limits"], resets=15432, steps=339072, steps_per_episode=26)
    assert len(info["returns"]) == 10 and len(set(info["probes"])) == 160
    assert info["interventions"] == {
        "learned": ("intact",),
        "cycled": ("intact", "swapped", "forget"),
    }
    assert "lengths" not in info and "narrow_interventions" not in info
    assert not set(room.context for _, room, _ in study.PROBES).intersection(
        k for k, _ in info["probes"]
    )
    with pytest.raises(ValueError):
        study.describe(exit_delay=True, cycle_keys=True)

    def stop():
        raise RuntimeError("abort before training")

    monkeypatch.setattr(study, "require_torch", stop)
    report = study.run(exit_delay=True)
    assert report["status"] == "incomplete" and "scores" not in report
    assert "abort before training" in report["reason"] and len(report["gate_work"]) == 4


def test_candidate_hash_binds_both_splits_and_every_seed(monkeypatch):
    info = study.describe(exit_delay=True)
    fits = {
        f"{s}_cycled": {seed: dict(weights="candidate") for seed in study.SEEDS}
        for s in info["partitions"]
    }
    report = dict(protocol=info, fits=fits)
    monkeypatch.setattr(delays, "CYCLED", sha256(b"candidate" * 24).hexdigest())
    delays.verify_weights(report)
    fits["repeated_cycled"][75]["weights"] = "drift"
    with pytest.raises(ValueError, match="differs"):
        delays.verify_weights(report)


@pytest.mark.parametrize("index", [8, 16, 24, 60])
def test_only_actual_forward_attempts_charge_one_tile(monkeypatch, index):
    _synthetic_grid(monkeypatch)

    class Floor:
        def __init__(self, color):
            assert color == "grey"

    monkeypatch.setattr(sys.modules["minigrid.core.world_object"], "Floor", Floor, raising=False)
    native = sys.modules["minigrid.minigrid_env"].MiniGridEnv
    calls = []

    def step(self, action):
        calls.append(action)
        return None, 0, False, False, {}

    monkeypatch.setattr(native, "step", step, raising=False)
    room = ROOMS[index]
    env = port._make_key_door_environment(room, "red", room.action_limit)
    env.actions = SimpleNamespace(forward=2)
    cell = (room.center_column + room.switch_side, 3)
    tile = env.grid[cell]
    env.front_pos = (4, 4)
    env.step(2)
    env.front_pos = cell
    env.step(0)
    assert not tile.can_overlap() and tile.attempts == 0
    for i in range(room.return_cost):
        assert not tile.can_overlap()
        env.step(2)
        assert tile.can_overlap() == (i + 1 == room.return_cost)
    assert calls == [2, 0] + [2] * room.return_cost
    other = port._make_key_door_environment(room, "red", room.action_limit)
    assert not other.grid[cell].can_overlap()


def _view(front, visible):
    image = np.ones((7, 7, 3), dtype=np.uint8)
    image[:, :, 1:] = 0
    image[3, 5, 0] = front
    if visible:
        image[2, 0] = (4, 5, 2)
    return port.encode_key_door_observation(dict(image=image, direction=3, mission=MISSION))


@pytest.mark.parametrize("index", [0, 8, 16, 24, 64])
def test_audit_requires_actual_repeats_and_separates_visibility(index):
    room = ROOMS[index]
    start = 9
    north = room.corner_row - 1
    cost = room.return_cost
    decision = start + north + max(cost - 1, 0)
    first_visible = start + max(north - 6, 0)
    steps = [(_view(1, i >= first_visible), 2, 0.0) for i in range(decision + 1)]
    steps[start + 3 : start + 3 + cost] = [(_view(3, True), 2, 0.0)] * cost
    row: study.Row = dict(second=True, reached=True, closed=False, headings=[0] * len(steps))
    with pytest.raises(ValueError, match="closed"):
        delays.audit(tuple(steps), row, room)
    row["closed"] = True
    delays.audit(tuple(steps), row, room)
    assert row["first_visible"] == first_visible and row["return_start"] == start
    assert len(row["blocked_forwards"]) == max(0, cost - 1)
    if cost > 1:
        steps[start + 3] = (_view(3, False), 2, 0.0)
        with pytest.raises(ValueError, match="transitions"):
            delays.audit(tuple(steps), row, room)
