"""Synthetic checks of the carried signal and analysis, without environment resets."""

from itertools import product

import pytest

from scripts import run_minigrid_exit_bend as study
from src.adapters.minigrid_exit_bend import BendRecall, bend_view, intervene, split_view
from src.adapters.minigrid_exit_recall import ExitRecall
from src.adapters.minigrid_exit_sensor import _pixel
from src.adapters.minigrid_exit_vision import ExitVision
from src.adapters.minigrid_return_gru import ReturnGRU


def frame(door=None, plane=3, keys=False, heading=3):
    data = [-1.0] * 148
    data[-1] = 2 * heading / 3 - 1
    for x in range(7):
        for y in range(6):
            data[_pixel(x, y)] = [-0.6, 1.0, -1.0]
    for y in range(plane + 1, 6):
        data[_pixel(3, y)] = [-0.8, -1.0, -1.0]
    if keys:
        data[_pixel(2, 6)] = [0.0, -0.2, -1.0]
        data[_pixel(4, 6)] = [0.0, -1.0, -1.0]
    if door:
        data[_pixel(*door)] = [-0.2, 1.0, 1.0]
    return tuple(data)


@pytest.mark.parametrize("x,plane", tuple(product((0, 6), (2, 3))))
def test_preview_separates_side_from_depth_only_at_keys(x, plane):
    pair = []
    for y in (plane, plane + 2):
        obs = frame((x, y), plane, True)
        center, preview, context = split_view(bend_view(obs), 3)
        assert center == frame(None, plane, True)
        assert sum(preview) == 1 and preview[2 * int(x == 6) + int(y > plane)] == 1
        assert bend_view(frame((x, y), plane)) == frame(None, plane)
        pair.append(preview)
    assert intervene(pair[0], "pooled") == intervene(pair[1], "pooled")
    assert intervene(pair[0], "swapped") == pair[1]
    assert split_view(frame(None, plane, True, 0), 3)[2] == context + 16
    with pytest.raises(ValueError):
        intervene(pair[0], "unknown")


def test_hide_diagonal_keep_contact_and_original_straight_glimpse():
    for x in (2, 4):
        assert bend_view(frame((x, 5))) == frame()
        assert bend_view(frame((x, 6))) == frame((x, 6))
        obs = frame((x, 3), keys=True)
        assert split_view(obs, 3)[:2] == (obs, (0.0,) * 4)
    assert bend_view(frame((3, 5))) == frame((3, 5))


def test_learn_opposing_actions_after_turn_and_preserve_zero_input():
    pytest.importorskip("torch")
    vision = ExitVision(ReturnGRU(seed=72, association=True), seed=72, rich=True)
    original = ExitRecall(vision, seed=72, anchored=True)
    model = BendRecall(vision, seed=72)
    assert original.digest() == ExitRecall.digest(model)
    landing = frame(plane=5, heading=2)
    traces = tuple(
        ((frame((0, y), keys=True), 2, 0.0), (frame(), 2, 0.0), (landing, a, 0.5))
        for y, a in ((3, 1), (5, 0))
    )
    with pytest.raises(ValueError, match="successful"):
        model.fit_bends((traces[0][:-1],), lambda: None)
    result = model.fit_bends(traces, lambda: None)
    assert result["examples"] == 6 and result["updates"] == 192
    assert original.digest() == ExitRecall.digest(model)
    with pytest.raises(ValueError, match="bounded"):
        model.fit_bends(traces, lambda: None)
    choices: dict[str, list[int]] = {}
    for mode in study.MODES:
        choices[mode] = []
        for seq in traces:
            state = None
            for obs in [seq[0][0]] + [frame()] * 8 + [landing]:
                action, state, _, _ = model.step(obs, state, mode=mode)
            choices[mode].append(action)
    assert choices["intact"] == [1, 0] and choices["swapped"] == [0, 1]
    for mode in ("pooled", "reset"):
        assert len(set(choices[mode])) == 1
    for obs in (frame(), landing, frame((2, 3), keys=True)):
        a, _, bits, inputs = model.step(obs, None)
        b, _, expected, earlier = original.step(obs, None, indexed=True)
        assert (a, bits, inputs) == (b, expected, earlier)


def test_fixed_work_and_incomplete_receipt(monkeypatch, tmp_path):
    assert len(study.PROBES) == 32 and len(study.TRAIN) == 8 and len(study.SEEDS) == 24
    limits = study.describe()["limits"]
    assert limits["resets"] == 56 + 24 * (32 * 4 + 24 * 6)
    assert limits["updates"] == 24 * (384 + 3 * 192)

    def stop():
        raise RuntimeError("stop before native work")

    monkeypatch.setattr(study, "require_torch", stop)
    report = study.run()
    assert report["status"] == "incomplete" and "stop before native" in report["reason"]
    assert "scores" not in report and "scores" not in report["straight"]
    p = tmp_path / "receipt.json"
    p.write_text("prior")
    with pytest.raises(FileExistsError):
        study.main(["--output", str(p)])
    assert p.read_text() == "prior"


def test_audit_counts_early_errors_in_denominator_and_pairs_opposite_doors():
    rows = []
    for i, (group, room, cue) in enumerate(study.PROBES):
        key = int((cue == "red") ^ room.swap_keys)
        elbow = int(room.exit_column == 7)
        choice = elbow if room.exit_row == 4 else 1 - elbow
        actions = (
            [2] * (7 - room.branch_row)
            + [key, 3, 1 - key]
            + [2] * (room.branch_row - 3)
            + [elbow, 2, 2, choice]
        )
        if i == 0:
            actions[0] = 3
        row = dict(
            group=group,
            context=room.context,
            cue=cue,
            actions=actions,
            total_return=0.0,
            truncated=True,
            terminated=False,
        )
        trace = tuple((frame(), a, 0.0) for a in actions)
        study._audit(trace, row, room, "intact")
        rows.append(row)
    scores = study._scores(rows)
    assert scores["bend_long"]["correct"] == 15 and scores["bend_long"]["both_choices"] == 7
    assert scores["bend_deep"]["correct"] == 16 and scores["bend_deep"]["paired"] == 8
