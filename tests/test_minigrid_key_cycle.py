"""Test the key-distance augmentation with synthetic, short TRAIN trajectories."""

import pytest

from scripts import run_minigrid_turn_transfer as study
from src.adapters import minigrid_exit_gate as gate
from src.adapters.minigrid_exit_memory import Bits
from src.adapters.minigrid_exit_recall import ExitRecall
from test_minigrid_exit_factors import backbone
from test_minigrid_exit_gate import _demo


def test_key_cycle_preserves_both_views_and_all_other_columns():
    torch = pytest.importorskip("torch")
    batch = torch.arange(4 * 2 * gate.INPUTS, device="cpu").view(4, 2, gate.INPUTS)
    original = batch.clone()
    for shift, order in enumerate(((14, 15, 16), (16, 14, 15), (15, 16, 14))):
        transformed = gate.cycle_keys(batch, shift)
        assert torch.equal(transformed[..., :14], original[..., :14])
        assert torch.equal(transformed[..., 14:17], original[..., list(order)])
        assert torch.equal(transformed[..., 17:], original[..., 17:])
        assert torch.equal(batch, original)


def test_matched_training_cycles_only_the_gate_batch_and_preserves_online_frames():
    torch = pytest.importorskip("torch")
    reference = backbone()
    demos = tuple(_demo(*study.TRAIN[i]) for i in study.selected("repeated"))
    control = gate.GatedRecall(reference, seed=69)
    cycled = gate.CycledRecall(reference, seed=69)
    assert control.digest() == cycled.digest()
    inputs: list[tuple[Bits, Bits]] = []
    for trace in demos:
        frames = gate.Frames()
        inputs.extend(frames(obs) for obs, _, _ in trace)
    original = torch.tensor(inputs, device="cpu", dtype=torch.float32)
    assert original[..., 14:17].any()
    receipts = []
    for model in (control, cycled):
        updates = 0

        def check_batch(network, args):
            nonlocal updates
            (batch,) = args
            if batch.ndim == 3:
                shift = updates % 3 if model is cycled else 0
                assert torch.equal(batch, gate.cycle_keys(original, shift))
                updates += 1

        with model.gate.register_forward_pre_hook(check_batch):
            receipts.append(model.fit_bends(demos, lambda: None))
        assert updates == model.gate_attempted == model.gate_updates == gate.GATE_UPDATES == 96
        assert model.bend_updates == 192
        assert ExitRecall.digest(model) == reference.digest()
        online = []

        def capture(network, args):
            online.append(args[0])

        with model.gate.register_forward_pre_hook(capture):
            for trace in demos:
                view = model.training_sensor()
                assert view.shutter is None
                frames = gate.Frames()
                for (obs, _, _), label in zip(trace, gate.targets(trace), strict=True):
                    sensed = view(obs)
                    assert sensed == (float(label == 0), float(label == 1), *obs)
                    if online:
                        expected = torch.tensor(frames(obs), dtype=torch.float32, device="cpu")
                        assert torch.equal(online.pop(), expected)

    for field in ("parameters", "gate_examples", "examples", "updates", "gate_updates"):
        assert receipts[0][field] == receipts[1][field]
    assert receipts[0]["parameters"] == 4032
    assert receipts[0]["gate_examples"] == 240
    assert control.gate_digest() != cycled.gate_digest()
