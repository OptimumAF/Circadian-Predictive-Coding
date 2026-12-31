"""TRAIN-only checks for delayed visual acquisition, without any simulator calls."""

import pytest

from scripts import run_minigrid_turn_transfer as study
from src.adapters import minigrid_exit_gate as gate
from src.adapters.minigrid_forward_gate import ForwardRecall
from src.adapters.minigrid_exit_recall import ExitRecall
from src.adapters.minigrid_exit_sensor import _pixel
from src.core.minigrid_key_door import _public_image
from test_minigrid_exit_factors import backbone
from test_minigrid_exit_gate import _demo


def test_gate_variants_pair_observed_and_missing_views_with_equal_work():
    torch = pytest.importorskip("torch")
    x = torch.arange(30 * 2 * 48, device="cpu").view(30, 2, 48)
    y = torch.full((30,), gate.WAIT, device="cpu")
    y[7], y[24] = 0, 1
    original = x.clone(), y.clone()
    batches = ForwardRecall.training_batches(x, y)
    assert len(batches) == 4
    for i, (b, l) in enumerate(batches):
        assert torch.equal(l.bincount(), y.bincount())
        assert b.shape == x.shape
        for start in (7, 24):
            v, h = start + i % 2, start + 1 - i % 2
            assert l[v] == y[start] and l[h] == gate.WAIT
            assert torch.equal(b[v, :, :33], x[v, :, :33])
            assert torch.equal(b[v, :, 33:], x[v, :, 18:33] if i == 3 else x[v, :, 33:])
            assert torch.equal(b[v, :, 14:], b[h, :, 14:]) and not b[h, :, :14].any()
    assert torch.equal(x, original[0]) and torch.equal(y, original[1])
    with pytest.raises(ValueError):
        ForwardRecall.training_batches(x, y * 0)


def _blank(obs):
    result = list(obs)
    image = _public_image(obs)
    for x in range(7):
        for y in range(7):
            if image[x, y, 0] == 4:
                result[_pixel(x, y)] = [-0.6, 1.0, -1.0]
    return tuple(result)


@pytest.mark.parametrize("split", study.corridors.SPLITS)
def test_forward_gate_waits_for_real_evidence_on_stretched_train_straights(split):
    pytest.importorskip("torch")
    reference = backbone()
    model = ForwardRecall(reference, seed=69)
    control = gate.CycledRecall(reference, seed=69)
    assert model.digest() == control.digest()
    demos = tuple(_demo(*study.TRAIN[i]) for i in study.selected(split))
    result = model.fit_bends(demos, lambda: None)
    assert result["gate_examples"] == result["examples"] == 240
    assert (
        result["parameters"] == 4032 and result["gate_updates"] == 96 and result["updates"] == 192
    )
    assert ExitRecall.digest(model) == reference.digest()
    for trace in demos:
        labels = gate.targets(trace)
        start = next(i for i, l in enumerate(labels) if l != gate.WAIT)
        side = labels[start]
        first, second = trace[start][0], trace[start + 1][0]
        for wait in (0, 1, 2, 5):
            sensor = model.training_sensor()
            assert sensor.shutter is None
            prefix = [o for o, _, _ in trace[:start]]
            if wait:
                prefix.extend([_blank(first)] + [_blank(second)] * (wait - 1))
            assert all(sensor(obs)[:2] == (0.0, 0.0) for obs in prefix)
            assert sensor(second if wait else first)[:2] == (float(side == 0), float(side == 1))
            assert sensor(second)[:2] == (0.0, 0.0)
