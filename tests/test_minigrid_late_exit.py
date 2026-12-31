"""Exercise learned late acquisition and protocol isolation with synthetic public views."""

import pytest

from scripts import run_minigrid_turn_transfer as study
from src.adapters.minigrid_exit_recall import ExitRecall
from src.adapters.minigrid_exit_reflection import reflect_context
from src.adapters.minigrid_late_exit import LateRecall
from test_minigrid_exit_factors import backbone
from test_minigrid_late_view import _approach


def test_only_original_camera_and_fixed_demonstration_budget(monkeypatch):
    protocol = study.describe(after_turn=True)
    assert protocol["study"] == "R4.2-660"
    assert protocol["heads"] == ("aligned", "late")
    assert protocol["partitions"] == study.describe(lateral=True)["partitions"]
    assert protocol["interventions"] == {
        "aligned": ("intact",),
        "late": ("intact", "pooled", "swapped", "forget"),
    }
    assert protocol["limits"]["resets"] == 72 + 24 * (2 * 64 + 5 * 128)
    assert protocol["limits"]["steps"] == 72 * 16 + 24 * (2 * 1024 + 5 * 2528)
    assert protocol["limits"]["updates"] == 12 * (768 + 4 * 192)
    with pytest.raises(ValueError):
        study.describe(lateral=True, after_turn=True)

    def stop():
        raise RuntimeError("abort before training")

    monkeypatch.setattr(study, "require_torch", stop)
    report = study.run(after_turn=True)
    assert report["status"] == "incomplete" and "scores" not in report
    assert "abort before training" in report["reason"]


def test_late_interventions_preserve_presence_and_blank_frames():
    for mode in study.LATE_MODES["late"]:
        assert LateRecall.intervention((0.0, 0.0), mode) == (0.0, 0.0)
        assert sum(LateRecall.intervention((1.0, 0.0), mode)) == 1.0
    assert LateRecall.intervention((0.0, 1.0), "pooled") == (0.5, 0.5)
    assert LateRecall.intervention((0.0, 1.0), "swapped") == (1.0, 0.0)
    with pytest.raises(ValueError):
        LateRecall.intervention((0.0, 1.0), "unknown")


def test_batched_write_matches_online_and_cannot_change_cue_or_pickup():
    torch = pytest.importorskip("torch")
    model = LateRecall(backbone(), seed=69)
    assert sum(p.numel() for p in model.extra) == 3632
    generator = torch.Generator().manual_seed(42)
    with torch.no_grad():
        model.read.normal_(generator=generator)
        views = torch.zeros(2, 10, 2)
        views[:, 5] = torch.eye(2)
        contexts = torch.tensor([[0, 16, 80, 64, 69, 80, 80, 93, 64, 65]] * 2)
        scores, state = model._residual(views, contexts)
        assert not scores[:, :3].count_nonzero()
        assert scores[:, 3:5].count_nonzero()
        assert torch.equal(scores[0, :5], scores[1, :5])
        assert not torch.equal(scores[0, 7], scores[1, 7])
        mirror, _ = model._residual(
            views.flip(-1), reflect_context(contexts) + 64 * (contexts >= 64)
        )
        torch.testing.assert_close(mirror, scores[..., [1, 0, 2, 3, 4, 5, 6]])
        memory = None
        for t in range(views.shape[1]):
            current, memory = model._residual(views[:, t : t + 1], contexts[:, t : t + 1], memory)
            torch.testing.assert_close(current, scores[:, t : t + 1])
        torch.testing.assert_close(memory, state)
        ready, source, blank = model._prior(state, "forget")
        assert torch.equal(ready, state[0]) and torch.equal(source, state[1])
        assert state[2].count_nonzero() and not blank.count_nonzero()
        erased, _ = model._residual(views[:, 7:8], contexts[:, 7:8], (ready, source, blank))
        assert torch.equal(erased[0], erased[1])


def test_short_synthetic_train_prefix_teaches_writes_and_frozen_cue_path():
    pytest.importorskip("torch")
    ref = backbone()
    model = LateRecall(ref, seed=69)
    before = model.write.weight.detach().clone()
    demos = []
    # Stop both route families at their choice. Supply a synthetic reward
    # there only for this optimizer and state-isolation fixture.
    for room, cue in study.TRAIN:
        key = int((cue == "red") ^ room.swap_keys)
        first, second, last = (int(t == "R") for t in study.pattern(room))
        moves = [2, key, 3, 1 - key, 2, 2, first]
        moves += [2, second, 2, 2, last] if room.switch_side else [2, 2, second]
        frames = list(_approach(room, 2 * key - 1))
        trace = tuple(
            (obs, a, float(t == len(moves) - 1))
            for t, (obs, a) in enumerate(zip(frames, moves, strict=True))
        )
        demos.append(trace)
    for batch in (demos[:16], demos[16:]):
        model = LateRecall(ref, seed=69)
        receipt = model.fit_bends(tuple(batch), lambda: None)
        assert receipt["loss_last"] < receipt["loss_first"]
        assert (model.write.weight[:, :2] != before[:, :2]).any()
        assert ExitRecall.digest(model) == ref.digest()
        for i in (0, 1, 4, 5):
            camera = study.routes.Camera(model, len(batch[i]) == 12, "intact")
            hidden = None
            for obs, _, _ in batch[i]:
                choice, hidden = camera.act(obs, hidden)
            assert choice == batch[i][-1][1]
