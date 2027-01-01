"""Isolate supervised gate optimization on synthetic TRAIN scenes, without resets."""

import pytest

from scripts import run_minigrid_turn_transfer as study
from src.adapters import minigrid_exit_gate as gate
from src.adapters.minigrid_exit_memory import Bits
from src.adapters.minigrid_forward_gate import BalancedRecall, DistractorRecall
from src.adapters.minigrid_late_exit import LateRecall
from test_minigrid_exit_factors import backbone
from test_minigrid_exit_gate import _demo


def test_each_write_gets_the_total_weight_of_fourteen_waits():
    torch = pytest.importorskip("torch")
    logits = torch.arange(90, device="cpu", dtype=torch.float32).reshape(30, 3) / 10
    labels = torch.full((30,), gate.WAIT, device="cpu")
    labels[7], labels[24] = 0, 1
    per_frame = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    assert torch.allclose(DistractorRecall.gate_loss(logits, labels), per_frame.mean())
    expected = (per_frame[labels == gate.WAIT].mean() + per_frame[labels != gate.WAIT].mean()) / 2
    assert torch.allclose(BalancedRecall.gate_loss(logits, labels), expected)
    assert BalancedRecall.training_batches is DistractorRecall.training_batches


@pytest.mark.parametrize("split", study.corridors.SPLITS)
def test_balanced_fit_learns_all_train_variants_across_seeds(monkeypatch, split):
    torch = pytest.importorskip("torch")
    # The frozen navigation network is unnecessary for checking gate logits.
    monkeypatch.setattr(LateRecall, "fit_bends", lambda *args: {})
    ref = backbone()
    demos = tuple(_demo(*study.TRAIN[i]) for i in study.selected(split))
    features: list[tuple[Bits, Bits]] = []
    labels = []
    for trace in demos:
        frames = gate.Frames()
        features.extend(frames(o) for o, _, _ in trace)
        labels.extend(gate.targets(trace))
    x = torch.tensor(features, device="cpu")
    y = torch.tensor(labels, device="cpu")
    trials = []
    for batch, target in BalancedRecall.training_batches(x, y):
        # Evaluate every prefix through acquisition plus the matched blank.
        start = (y != gate.WAIT).nonzero().flatten()
        mask = torch.arange(len(y), device="cpu").view(-1, 15) <= (start + 1).view(-1, 1)
        for shift in range(3):
            trials.append((gate.cycle_keys(batch, shift)[mask.flatten()], target[mask.flatten()]))
    test_x = torch.cat([b for b, _ in trials])
    test_y = torch.cat([v for _, v in trials])
    errors = {}
    for seed in study.SEEDS:
        model = BalancedRecall(ref, seed=seed)
        assert model.digest() == DistractorRecall(ref, seed=seed).digest()
        receipt = model.fit_bends(demos, lambda: None)
        assert receipt["parameters"] == 4032 and receipt["gate_updates"] == 96
        with torch.no_grad():
            sides = model.gate(test_x).squeeze(-1)
            score, side = sides.max(dim=1)
            predicted = torch.where(score > 0, side, gate.WAIT)
            if not torch.equal(predicted, test_y):
                errors[seed] = int((predicted != test_y).sum())
    assert not errors, errors
