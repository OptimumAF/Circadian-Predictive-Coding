"""Check the learned acquisition and matched shutter on synthetic TRAIN views only."""

import pytest

from scripts import run_minigrid_turn_transfer as study
from src.adapters import minigrid_exit_gate as gate
from src.adapters.minigrid_exit_recall import ExitRecall
from src.adapters.minigrid_late_exit import LateRecall
from test_minigrid_exit_factors import backbone
from test_minigrid_late_view import _approach, _scene


def _demo(room, cue):
    key = int((cue == "red") ^ room.swap_keys)
    first, second, last = (int(t == "R") for t in study.pattern(room))
    moves = [2, key, 3, 1 - key, 2, 2, first]
    moves += [2, second, 2, 2, last] if room.switch_side else [2, 2, second, 2, last]
    moves += [5, 2, 2]
    # Only the synthetic approach is relevant. Use plain contact views for the tail.
    images = list(_approach(room, 2 * key - 1))
    images.extend([_scene(3, door=(3, 5))] * (len(moves) - len(images)))
    return tuple(
        (obs, a, float(t == 14)) for t, (obs, a) in enumerate(zip(images, moves, strict=True))
    )


def test_labels_depend_only_on_train_actions_and_reject_ambiguous_runs():
    for room, cue in study.TRAIN:
        trace = _demo(room, cue)
        actions = [a for _, a, _ in trace]
        t = 9 if room.switch_side else 7
        labels = [gate.WAIT] * 15
        labels[t] = actions[t + 2]
        assert gate.targets(tuple(((), a, 0.0) for a in actions)) == labels
        with pytest.raises(ValueError, match="ambiguous"):
            gate.targets(trace[:t] + trace[t + 1 :])


def test_network_can_write_without_pickup_turn_or_visible_lock(monkeypatch):
    torch = pytest.importorskip("torch")

    def forbidden():
        raise AssertionError("fixed filter reached")

    monkeypatch.setattr(gate, "LateView", forbidden)
    frame = _scene(3, key=False, door=(0, 0))

    def scores(x):
        return torch.tensor([[-1.0], [2.0]])

    view = gate.GateView(scores, fixed=False)
    assert view(frame) == (0.0, 1.0, *frame)
    assert view(frame) == (0.0, 0.0, *frame)
    blank = list(frame)
    blank[:3] = blank[3:6]
    assert not any(gate.gate_pixels(tuple(blank))[0][:7])
    assert gate.GateView(scores, fixed=False)(tuple(blank))[:2] == (0.0, 1.0)

    def wait(x):
        return torch.tensor([[-2.0], [-1.0]])

    assert gate.GateView(wait, fixed=False)(frame)[:2] == (0.0, 0.0)
    assert gate.GateView(wait, fixed=False, early=True)(frame)[:2] == (0.0, 1.0)


def test_fixed_filter_cannot_supply_the_side():
    torch = pytest.importorskip("torch")

    def choose_right(x):
        return torch.tensor([[-2.0], [-1.0]])

    view = gate.GateView(choose_right, fixed=True)
    assert view(_scene(3))[:2] == (0.0, 0.0)
    left = _scene(2, door=(2, 4))
    assert view(left)[:2] == (0.0, 1.0)
    assert view(_scene(3))[:2] == (0.0, 0.0)


@pytest.mark.parametrize("split", study.corridors.SPLITS)
def test_equal_capacity_and_train_acquisition_with_frozen_backbone(split):
    torch = pytest.importorskip("torch")
    ref = backbone()
    demos = tuple(_demo(*study.TRAIN[i]) for i in study.selected(split))
    pair = [cls(ref, seed=69) for cls in study.GATE_HEADS.values()]
    assert pair[0].digest() == pair[1].digest()
    before = pair[0].gate_digest()
    for model in pair:
        receipt = model.fit_bends(demos, lambda: None)
        assert receipt["gate_examples"] == receipt["examples"] == 240
        assert receipt["parameters"] == 4032
        assert model.gate_updates == model.gate_attempted == 96
        assert model.bend_updates == 192
        assert ExitRecall.digest(model) == ref.digest()
        assert model.gate_digest() != before
        with pytest.raises(ValueError, match="one short"):
            model.fit_bends(demos, lambda: None)
        for trace in demos:
            sensor = model.training_sensor()
            for (obs, _, _), label in zip(trace, gate.targets(trace), strict=True):
                center, bits, context = model.split(sensor(obs), 3)
                assert bits == (float(label == 0), float(label == 1))
                assert (center, context) == gate.split_late(obs, 3)[::2]
    assert pair[0].digest() == pair[1].digest()
    with torch.no_grad():
        pair[0].gate[0].weight[0, 0] += 1
    assert pair[0].digest() != pair[1].digest()
    assert LateRecall.digest(pair[0]) == LateRecall.digest(pair[1])


def test_protocol_isolation_limits_and_incomplete_fit(monkeypatch):
    protocol = study.describe(learn_gate=True)
    old = study.describe(after_turn=True)
    assert protocol["study"] == "R4.2-663"
    assert protocol["heads"] == ("learned", "fixed")
    assert protocol["interventions"] == {
        "learned": ("intact", "early", "swapped", "forget"),
        "fixed": ("intact",),
    }
    assert protocol["limits"] == dict(old["limits"], updates=18432 + 48 * 96)
    assert protocol["partitions"] == old["partitions"]
    with pytest.raises(ValueError):
        study.describe(after_turn=True, learn_gate=True)

    def stop():
        raise RuntimeError("abort")

    monkeypatch.setattr(study, "require_torch", stop)
    report = study.run(learn_gate=True)
    assert report["status"] == "incomplete" and "scores" not in report
    assert len(report["gate_work"]) == 4
    assert all(w == dict(attempted=0, updates=0) for w in report["gate_work"].values())
