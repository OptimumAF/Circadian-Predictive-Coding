"""Test the pre-pickup distractors with TRAIN examples, without native calls."""

import pytest

from scripts import run_minigrid_turn_transfer as study
from src.adapters import minigrid_exit_gate as gate
from src.adapters.minigrid_forward_gate import DistractorRecall, ForwardRecall
from test_minigrid_exit_factors import backbone
from test_minigrid_exit_gate import _demo
from test_minigrid_forward_gate import _blank


def test_only_wait_features_change_within_each_train_trace():
    torch = pytest.importorskip("torch")
    x = torch.arange(30 * 2 * 48, device="cpu").view(30, 2, 48)
    y = torch.full((30,), gate.WAIT, device="cpu")
    y[7], y[24] = 0, 1
    original = x.clone(), y.clone()
    old = ForwardRecall.training_batches(x, y)
    new = DistractorRecall.training_batches(x, y)
    for i, ((a, b), (c, d)) in enumerate(zip(old, new, strict=True)):
        assert torch.equal(b, d)
        for t, start in ((0, 7), (15, 24)):
            assert torch.equal(a[t + 2 : t + 15], c[t + 2 : t + 15])
            if i == 0:
                assert torch.equal(a, c)
                continue
            for j in (t, t + 1):
                assert d[j] == gate.WAIT and torch.equal(c[j, :, :14], x[start, :, :14])
                assert torch.equal(c[j, :, 14:18], x[j, :, 14:18])
                assert torch.equal(c[j, :, 23:33], x[j, :, 23:33])
            assert torch.equal(c[t + 1, :, 18:23], x[t + 1, :, 18:23])
            if i >= 2:
                assert torch.equal(c[t, :, 18:23], x[t + 5, :, 18:23])
                assert torch.equal(c[t + 1, :, 33:], c[t, :, 18:33])
                prev = x[t, :, 18:33] if i == 2 else c[t, :, 18:33]
                assert torch.equal(c[t, :, 33:], prev)
    assert torch.equal(x, original[0]) and torch.equal(y, original[1])


@pytest.mark.parametrize("split", study.corridors.SPLITS)
def test_wait_on_distractors_and_acquire_after_motion(split):
    torch = pytest.importorskip("torch")
    ref = backbone()
    model = DistractorRecall(ref, seed=69)
    assert model.digest() == ForwardRecall(ref, seed=69).digest()
    demos = tuple(_demo(*study.TRAIN[i]) for i in study.selected(split))
    receipt = model.fit_bends(demos, lambda: None)
    assert receipt["parameters"] == 4032
    assert receipt["examples"] == receipt["gate_examples"] == 240
    assert receipt["updates"] == 192 and receipt["gate_updates"] == 96
    for trace in demos:
        y = gate.targets(trace)
        p = next(i for i, v in enumerate(y) if v != gate.WAIT)
        frames = gate.Frames()
        x = torch.tensor([frames(o) for o, _, _ in trace], device="cpu")
        for b, _ in DistractorRecall.training_batches(x, torch.tensor(y, device="cpu")):
            assert model.gate(b[:2]).max().item() <= 0
        for delay in (0, 1, 3):
            view = model.training_sensor()
            assert view.shutter is None
            before = [o for o, _, _ in trace[:p]]
            if delay:
                before.extend([_blank(trace[p][0])] + [_blank(trace[p + 1][0])] * (delay - 1))
            assert all(view(o)[:2] == (0.0, 0.0) for o in before)
            assert view(trace[p + int(delay > 0)][0])[:2] == (float(y[p] == 0), float(y[p] == 1))
