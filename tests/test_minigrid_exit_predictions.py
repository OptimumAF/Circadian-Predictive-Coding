"""Synthetic checks for calibrated visual evidence, without native environment calls."""

from itertools import product
from types import SimpleNamespace

import pytest

from scripts import run_minigrid_exit_geometry as study
from src.adapters.minigrid_exit_recall import ExitRecall, _batch, sequences
from src.adapters.minigrid_exit_vision import ExitVision
from src.adapters.minigrid_return_gru import ReturnGRU


def wall(x, distance):
    data = [-1.0] * 148
    for col in range(1, 6):
        i = (7 * col + 6 - distance) * 3
        data[i : i + 3] = [-0.2, 1.0, 1.0] if col == x else [-0.6, 1.0, -1.0]
    return tuple(data)


def test_empty_memory_cannot_invent_or_remove_a_door_even_with_biased_weights():
    torch = pytest.importorskip("torch")
    vision = ExitVision(ReturnGRU(), seed=79, rich=True)
    original = ExitRecall(vision, seed=79)
    model = ExitRecall(vision, seed=79, anchored=True)
    assert model.digest() == original.digest()
    with torch.no_grad():
        for m in (original, model):
            m.head[-1].bias.copy_(torch.tensor([50.0, -50.0]))
        # Exhaust all five public bits, including impossible combinations.
        inputs = torch.tensor(
            [list(bits) + [0, 0] for bits in product((0, 1), repeat=5)], dtype=torch.float32
        )[None]
        predicted, state = model._forward(inputs)
        assert not state.count_nonzero()
        assert torch.equal(predicted, 3 * (2 * inputs[..., 3:5] - 1))
        assert not torch.equal(original._forward(inputs)[0] >= 0, predicted >= 0)


def test_visual_repair_can_still_learn_both_missing_and_mirrored_bearings():
    pytest.importorskip("torch")
    vision = ExitVision(ReturnGRU(seed=79, association=True), seed=79, rich=True)
    frozen = vision.digest()
    model = ExitRecall(vision, seed=79, anchored=True)
    demos = tuple(
        tuple((wall(x, d), 2, 0.5 if d == 1 else 0.0) for d in (4, 3, 2, 1)) for x in (2, 4)
    )
    traces = sequences(demos, lambda: None) * 16
    with pytest.raises(ValueError, match="bounded"):
        _batch(study.require_torch(), traces)
    result = model.fit(traces, lambda: None, augmented=True)
    assert result["examples"] == 896 and model.updates == 192 and vision.digest() == frozen
    for mode in ("obscured", "ambiguous"):
        for i, episode in enumerate(demos):
            camera = study.recall.Camera(model, mode, 4, reset=False, indexed=True)
            state = None
            for obs, _, _ in episode:
                _, state = camera.act(obs, state)
            assert camera.frames[-1] >> 15 == i + 1
            _, _, frame, _ = model.step(wall(0, 1), None, indexed=True)
            assert frame[-2:] == (0.0, 0.0)


def test_bit_audit_distinguishes_a_missed_bearing_from_a_false_positive():
    trace = ((wall(2, 1), 0, 0.0), (wall(4, 1), 1, 0.0), (wall(0, 1), 1, 0.0))
    row: dict = dict(feature_masks=[2 << 15, 0, 3 << 15], repair_inputs=[1, 25, 5])
    study._audit_doors(trace, row, 2)
    assert row["targets"] == [1, 2, 0]
    assert study._door_counts([row]) == dict(
        frames=3,
        positive_bits=2,
        false_bits=3,
        missed_bits=2,
        adjacent_frames=1,
        adjacent_false_bits=2,
    )
    with pytest.raises(ValueError, match="incomplete"):
        study._audit_doors(trace[:-1], row, 2)


def test_targets_are_measured_after_shutter_and_before_mirroring():
    # Turning right puts a distant door on the left of the forward row.
    turned = wall(1, 1)[:-1] + (2 / 3 - 1,)
    trace = ((wall(2, 4), 1, 0.0), (turned, 0, 0.0), (wall(4, 1), 1, 0.0))
    row: dict = dict(feature_masks=[0, 0, 2 << 15], repair_inputs=[0, 0, 25])
    study._audit_doors(trace, row, 5)
    assert row["targets"] == [0, 0, 2]
    assert study._door_counts([row])["false_bits"] == 0
    study._audit_doors(trace, row, 2)
    assert row["targets"] == [0, 1, 2]


def test_limits_and_failure_before_native_work(monkeypatch):
    protocol = study.describe()
    assert len(protocol["transfer"]) == 24
    assert set(study.SEEDS) - set(study.ORIGINAL) == set(range(88, 100))
    assert len(set(study.VIEWS)) == 6
    assert protocol["limits"]["resets"] == 40 + 24 * 400 + 36 * 3 * 24 * 6
    assert protocol["limits"]["updates"] == 36 * (384 + 192 + 3 * 192)
    assert all(r.spacing_role == "probe_test" for _, r, _ in study.PROBES)
    monkeypatch.setattr(study, "require_torch", lambda: SimpleNamespace(get_num_threads=lambda: 2))
    report = study.run()
    assert report["status"] == "incomplete" and "OMP" in report["reason"]
    assert not report["training"] and not report["cap"]
    assert all("scores" not in arm for arm in report["arms"].values())


def test_preserve_existing_receipt(tmp_path):
    output = tmp_path / "existing.json"
    output.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        study.main(["--output", str(output)])
    assert output.read_bytes() == b"keep"
