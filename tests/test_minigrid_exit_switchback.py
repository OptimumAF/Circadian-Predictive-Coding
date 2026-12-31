"""Synthetic checks of route evidence, paired controls and scoring."""

from itertools import product

import pytest

from scripts import run_minigrid_exit_switchback as study
from src.adapters.minigrid_exit_bend import BendRecall
from src.adapters.minigrid_exit_recall import ExitRecall
from src.adapters.minigrid_exit_sensor import _pixel
from src.adapters.minigrid_exit_switchback import RouteRecall, manipulate, split_route, switch_view
from src.adapters.minigrid_exit_vision import ExitVision
from src.adapters.minigrid_return_gru import ReturnGRU


def image(heading=3, *, plane=3, lane=2, door=None, keys=False):
    data = [-1.0] * 148
    data[-1] = heading * 2 / 3 - 1
    for x in range(7):
        for y in range(7):
            data[_pixel(x, y)] = [-0.6, 1.0, -1.0]
    for y in range(plane + 1, 7):
        data[_pixel(3, y)] = [-0.8, -1.0, -1.0]
    data[_pixel(lane, plane + 1)] = [-0.8, -1.0, -1.0]
    if keys:
        data[_pixel(2, 6)] = [0.0, -0.2, -1.0]
        data[_pixel(4, 6)] = [0.0, -1.0, -1.0]
    if door:
        data[_pixel(*door)] = [-0.2, 1.0, 1.0]
    return tuple(data)


@pytest.mark.parametrize("heading,plane,lane", tuple(product(range(4), (2, 3), (2, 4))))
def test_only_glimpse_changes_when_opposite_exit_becomes_visible(heading, plane, lane):
    pair = []
    for x in (2 * lane - 3, 3):
        frame = image(heading, plane=plane, lane=lane, door=(x, plane - 1), keys=True)
        center, bits, context = split_route(switch_view(frame), heading)
        assert center == image(heading, plane=plane, lane=lane, keys=True)
        assert sum(bits) == 1 and bits[4 + 2 * int(lane == 4) + int(x == 3)] == 1
        assert context == 0
        pair.append(bits)
    assert manipulate(pair[0], "pooled") == manipulate(pair[1], "pooled")
    assert manipulate(pair[0], "swapped") == pair[1]
    assert manipulate(pair[0], "intact") == pair[0]


def test_final_side_is_hidden_but_facing_door_can_be_unlocked():
    for x in (2, 4):
        assert switch_view(image(door=(x, 6))) == image()
    assert switch_view(image(door=(3, 5))) == image(door=(3, 5))
    assert split_route(image(door=(0, 3), keys=True), 3)[1] == (1.0,) + (0.0,) * 7


def test_shared_readout_retains_signal_through_two_turns_without_mutating_reference():
    pytest.importorskip("torch")
    vision = ExitVision(ReturnGRU(seed=67, association=True), seed=67, rich=True)
    ref = BendRecall(vision, seed=67)
    frozen = ref.digest()
    model = RouteRecall(ref, seed=67)
    assert ExitRecall.digest(model) == ExitRecall.digest(ref)
    rows = tuple(
        ((image(door=(x, 2), keys=True), 2, 0.0), (image(2), 1, 0.0), (image(plane=5), a, 0.5))
        for x, a in ((1, 0), (3, 1))
    )
    fit = model.fit_bends(rows * 16, lambda: None)
    assert fit["examples"] == 96 and ref.digest() == frozen
    for k in range(4):
        for x, expected in ((1, 0), (3, 1)):
            state = None
            for frame in [
                image(k, plane=2, door=(x, 1), keys=True),
                image((k + 3) % 4),
                image(k, plane=5),
            ]:
                action, state, _, _ = model.step(frame, state)
            assert action == expected


def test_shortest_prefix_audit_counts_missed_corner():
    camera = study.Camera(RouteRecall.__new__(RouteRecall), True, "intact")
    histories = []
    for k in range(4):
        rows = []
        for i, (group, r, cue) in enumerate(study.schedule(True, k)):
            key = int((cue == "red") ^ r.swap_keys)
            first = int(r.switch_side > 0)
            choice = first if r.exit_column != 4 else 1 - first
            actions = (
                [2] * (7 - r.branch_row)
                + [key, 3, 1 - key]
                + [2] * (r.branch_row - 3)
                + [first, 2, 1 - first, 2, 2, choice, 5, 2, 2]
            )
            assert len(actions) == 16
            if i == 1:
                actions[9] = first
            row = dict(
                group=group,
                context=r.context,
                cue=cue,
                actions=actions,
                total_return=0.0,
                truncated=True,
                terminated=False,
            )
            trace = tuple((image((k + 3) % 4), a, 0.0) for a in actions)
            study._audit(trace, row, r, camera)
            rows.append(row)
        results = study._scores(rows, True, k)
        assert results["switch_long"]["second"] == 15
        assert results["switch_long"]["paired"] == 7
        assert results["switch_deep"]["correct"] == 16
        histories.append([r["history_sha256"] for r in rows])
    assert all(q == histories[0] for q in histories)


def test_schedule_and_no_scores_after_resource_failure(monkeypatch, tmp_path):
    protocol = study.describe()
    assert len(protocol["rooms"]) == 8 and len(protocol["train"]) == 16
    assert protocol["limits"]["resets"] == 72 + 12 * 4 * 32 * 7
    assert protocol["limits"]["updates"] == 12 * (384 + 4 * 192)

    def abort():
        raise RuntimeError("stop before work")

    monkeypatch.setattr(study, "require_torch", abort)
    report = study.run()
    assert report["status"] == "incomplete" and "scores" not in report
    assert "stop before work" in report["reason"]
    p = tmp_path / "old.json"
    p.write_text("keep")
    with pytest.raises(FileExistsError):
        study.main(["--output", str(p)])
    assert p.read_text() == "keep"
