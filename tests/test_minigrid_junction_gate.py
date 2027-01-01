"""Test projected camera geometry separately from synthetic TRAIN-only fits."""

import pytest

from scripts import run_minigrid_turn_transfer as study
from src.adapters.minigrid_exit_gate import Frames, GateView, WAIT, targets
from src.adapters.minigrid_exit_recall import ExitRecall
from src.adapters.minigrid_exit_sensor import _pixel
from src.adapters.minigrid_forward_gate import BalancedRecall
from src.adapters.minigrid_junction_gate import JunctionFrames, JunctionRecall
from test_minigrid_exit_factors import backbone
from test_minigrid_exit_gate import _demo
from test_minigrid_late_view import _approach, _scene
from test_minigrid_post_pickup import ROOMS


def _with_lock(frame, side, step):
    # Project the additional lateral lock, which _approach treats as wall.
    cell = _pixel(3 + side, 2 + step)
    result = list(frame)
    result[cell] = _scene(3, door=(3 + side, 2 + step))[cell]
    return tuple(result)


def test_lateral_and_terminal_locks_have_different_public_floor_context():
    for room in ROOMS:
        if not room.decoy_cell:
            continue
        original, junction = Frames(), JunctionFrames()
        for index, obs in enumerate(_approach(room, 1)):
            lateral = 9 <= index <= 13
            if lateral:
                obs = _with_lock(obs, room.switch_side, index - 9)
            before = original(obs)
            after = junction(obs)
            for old, new in zip(before, after, strict=True):
                assert len(old) == len(new) == 48
                assert new[:7] + new[9:12] + new[14:] == old[:7] + old[9:12] + old[14:]
                floor = new[7:9] + new[12:14]
                expected = (1, 1, 0, 0) if room.lateral_steps == 4 else (0, 0, 1, 1)
                assert floor == (expected if lateral else (0, 0, 0, 0))


def test_no_write_veto_even_with_a_visible_passage():
    pytest.importorskip("torch")
    room = ROOMS[8]
    obs = _with_lock(list(_approach(room, 1))[9], room.switch_side, 0)

    def scores(x):
        assert x[:, 7:9].all()
        return x.new_tensor([[-1], [2]])

    sensor = GateView(scores, fixed=False, frames=JunctionFrames())
    assert sensor(obs)[:2] == (0, 1)
    assert sensor(obs)[:2] == (0, 0)


def test_opening_examples_replace_only_tail_waits_from_the_same_trace():
    torch = pytest.importorskip("torch")
    x = torch.arange(30 * 2 * 48, device="cpu").view(30, 2, 48)
    y = torch.full((30,), WAIT, device="cpu")
    y[7], y[24] = 0, 1
    original = x.clone(), y.clone()
    batches = JunctionRecall.training_batches(x, y)
    for (features, labels), (base, truth) in zip(
        batches, BalancedRecall.training_batches(x, y), strict=True
    ):
        assert torch.equal(labels, truth)
        for start in (0, 15):
            write = start + (truth[start : start + 15] != WAIT).nonzero().item()
            for i, columns in enumerate(([7, 8], [12, 13], [7, 8, 12, 13])):
                slot = start + 12 + i
                assert labels[slot] == WAIT
                base[slot] = base[write]
                base[slot, :, columns] = 1
        assert torch.equal(features, base)
    assert torch.equal(x, original[0]) and torch.equal(y, original[1])


@pytest.mark.parametrize("split", study.corridors.SPLITS)
def test_matched_capacity_acquires_exit_on_all_short_train_views(split):
    pytest.importorskip("torch")
    ref = backbone()
    model = JunctionRecall(ref, seed=69)
    assert model.digest() == BalancedRecall(ref, seed=69).digest()
    demos = tuple(_demo(*study.TRAIN[i]) for i in study.selected(split))
    result = model.fit_bends(demos, lambda: None)
    assert result["gate_examples"] == result["examples"] == 240
    assert (
        result["parameters"] == 4032 and result["gate_updates"] == 96 and result["updates"] == 192
    )
    assert ExitRecall.digest(model) == ref.digest()
    for demo in demos:
        sensor = model.training_sensor()
        assert isinstance(sensor.frames, JunctionFrames) and sensor.shutter is None
        for (obs, _, _), label in zip(demo, targets(demo), strict=True):
            assert sensor(obs)[:2] == (label == 0, label == 1)
