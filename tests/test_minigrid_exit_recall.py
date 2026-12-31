"""Test delayed visual learning and study accounting with synthetic public frames."""

from types import SimpleNamespace

import pytest

from scripts import run_minigrid_exit_recall as study
from src.adapters.minigrid_exit_recall import ExitRecall, TRAIN_VIEWS, sequences, _batch
from src.adapters.minigrid_exit_vision import ExitVision
from src.adapters.minigrid_return_gru import ReturnGRU


def frame(x, depth):
    data = [-1.0] * 148
    for col in range(1, 6):
        i = (7 * col + 6 - depth) * 3
        data[i : i + 3] = [-0.2, 1.0, 1.0] if col == x else [-0.6, 1.0, -1.0]
    return tuple(data)


def trace(x, blanks=2):
    return tuple((frame(x, d), 2, 0.5 if d == 1 else 0.0) for d in (4, 3, *([2] * blanks), 1))


def test_training_resets_history_and_excludes_longest_gaps():
    seq = sequences((trace(2), trace(4, 3)), lambda: None)
    assert len(seq) == 14 and max(d for _, d in TRAIN_VIEWS) == 4
    assert all(rows[0][1] == (0.0, 0.0) for rows in seq)
    assert study._training_delays(seq) == {"1": 4, "3": 2, "4": 4, "5": 2}
    assert seq[-1][-1] == ((1.0, 0.0, 0.0, 1.0, 1.0), (0.0, 0.0), (0.0, 1.0))
    with pytest.raises(ValueError, match="successful"):
        sequences((((frame(2, 2), 2, -1.0),),), lambda: None)


def test_recurrent_learning_and_selective_reset():
    torch = pytest.importorskip("torch")
    vision = ExitVision(ReturnGRU(seed=64, association=True), seed=64, rich=True)
    frozen = vision.digest()
    rng = torch.get_rng_state().clone()
    model = ExitRecall(vision, seed=64)
    assert torch.equal(rng, torch.get_rng_state())
    assert sum(p.numel() for p in model.parameters) == 754
    before = model.digest()
    examples = sequences((trace(2), trace(4), trace(2, 3), trace(4, 3)), lambda: None)
    data, mask = _batch(torch, examples)
    assert int(mask.sum()) == 154 and not mask[0, -1]
    fit = model.fit(examples, lambda: None)
    assert fit["examples"] == 154 and fit["updates"] == model.updates_attempted == 192
    assert model.digest() != before and vision.digest() == frozen
    assert all(p.grad is None for p in vision.head.parameters())
    with pytest.raises(ValueError, match="one fit"):
        model.fit(examples, lambda: None)
    for mode in ("obscured", "ambiguous"):
        for reset in (False, True):
            decisions = []
            hashes = []
            for x in (2, 4):
                camera = study.Camera(model, mode, 4, reset=reset)
                hidden = reference = None
                episode = trace(x)
                for obs, _, _ in episode:
                    _, hidden = camera.act(obs, hidden)
                    _, reference = vision.act(obs, reference)
                    assert all(torch.equal(a, b) for a, b in zip(hidden[0], reference, strict=True))
                row: dict = {}
                camera.audit(episode, row)
                assert row["lag"] == 4 and row["decision"] == 4
                assert row["repair_inputs"][-1] >> 5 == 0
                hashes.append(row["interval_sha256"])
                decisions.append(row["feature_masks"][-1] >> 15)
            assert hashes[0] == hashes[1]
            if reset:
                assert decisions[0] == decisions[1]
            else:
                assert decisions == [1, 2]


def test_batch_matches_online_and_aborted_fit_leaves_policy_intact():
    torch = pytest.importorskip("torch")
    model = ExitRecall(ExitVision(ReturnGRU(), seed=71, rich=True), seed=71)
    examples = sequences((trace(2), trace(4, 3)), lambda: None)
    data, mask = _batch(torch, examples)
    with torch.no_grad():
        batch, _ = model._forward(data[..., :-2])
        state = None
        for i in range(data.shape[1]):
            step, state = model._forward(data[:, i : i + 1, :-2], state)
            torch.testing.assert_close(step[:, 0], batch[:, i])
    assert mask.shape == batch.shape[:2]
    before = model.digest()

    def stop():
        raise RuntimeError("budget")

    with pytest.raises(RuntimeError, match="budget"):
        model.fit(examples, stop)
    assert model.digest() == before and model.updates_attempted == 0
    model.head[-1].bias.detach().fill_(float("nan"))
    with pytest.raises(ValueError, match="nonfinite"):
        model.step(frame(2, 2), None)


def test_schedule_covers_visible_distances_and_no_glimpse(monkeypatch):
    plan = study.describe()
    assert len(study.VIEWS) == len(set(study.VIEWS)) == 12
    assert sum(v["count"] for v in plan["probe_views"]) == 400
    assert plan["limits"]["resets"] == 32 + 400 * 12 * 3
    assert plan["limits"]["updates"] == 12 * (384 + 192 * 3)
    for mode, d in study.VIEWS:
        rooms = study.schedule(mode, d)
        if d in (3, 4, 5, 6):
            assert all(room.start_row - 1 >= d for _, room, _ in rooms)
            assert len(rooms) == (24 if d == 6 else 32)
        if d == 7:
            assert len(rooms) == 32
    with pytest.raises(ValueError, match="viewing"):
        study.schedule("clear", 6)
    monkeypatch.setattr(study, "require_torch", lambda: SimpleNamespace(get_num_threads=lambda: 2))
    report = study.run()
    assert report["status"] == "incomplete" and "OMP" in report["reason"]
    assert all("scores" not in arm for arm in report["arms"].values())
    assert report["train_work"]["resets_attempted"] == 0


def test_preserve_existing_receipt(tmp_path):
    output = tmp_path / "keep.json"
    output.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        study.main(["--output", str(output)])
    assert output.read_bytes() == b"keep"


def test_indexed_state_writes_previous_view_and_advances_every_direction():
    torch = pytest.importorskip("torch")
    model = ExitRecall(ExitVision(ReturnGRU(), seed=64, rich=True), seed=64)
    before = model.digest()
    with torch.no_grad():
        bank = None
        separate = [None] * 4
        previous = 3
        for heading, preview in ((3, (0, 0)), (0, (1, 0)), (0, (0, 0)), (3, (0, 1)), (1, (0, 0))):
            x = torch.tensor([[[1.0, 0.0, 0.0, 0.0, 1.0, *preview]]])
            result, states = model._indexed(x, bank, heading)
            for direction in range(4):
                other = x.clone()
                if direction != previous:
                    other[..., 5:] = 0
                logits, separate[direction] = model._forward(other, separate[direction])
                torch.testing.assert_close(
                    states[:, direction : direction + 1], separate[direction]
                )
                if direction == heading:
                    torch.testing.assert_close(result, logits)
            previous, bank = heading, (states, heading)
    assert model.digest() == before


def test_indexed_camera_starts_empty_and_keeps_action_memory_separate():
    torch = pytest.importorskip("torch")
    vision = ExitVision(ReturnGRU(seed=64, association=True), seed=64, rich=True)
    model = ExitRecall(vision, seed=64)
    reference = hidden = None
    for heading in (3, 0, 1, 2, 3):
        obs = frame(2, 3)[:-1] + (2 * heading / 3 - 1,)
        _, hidden, _, _ = model.step(obs, hidden, indexed=True)
        _, reference = vision.act(obs, reference)
        assert all(torch.equal(a, b) for a, b in zip(reference, hidden[0], strict=True))
        assert hidden[1][1] == heading
    _, fresh, _, inputs = model.step(frame(2, 3), None, indexed=True)
    assert inputs[-2:] == (0.0, 0.0) and not torch.count_nonzero(fresh[1][0])
    with pytest.raises(ValueError, match="intervention"):
        model.step(frame(2, 3), None, indexed=True, reset=True)


def test_indexed_schedule_separates_reproduced_and_new_initializations(monkeypatch):
    plan = study.describe(indexed=True)
    groups = plan["seeds"]["model"]
    assert groups == {"indexed": tuple(range(64, 88)), "recall": tuple(range(76, 88))}
    assert plan["limits"]["updates"] == 24 * (384 + 192 + 192)
    assert sum(map(len, groups.values())) * 400 + 32 == plan["limits"]["resets"]
    assert study.describe()["study"] == "R4.2-632"
    monkeypatch.setattr(study, "require_torch", lambda: SimpleNamespace(get_num_threads=lambda: 2))
    result = study.run(indexed=True)
    assert "one_frame" not in result and result["status"] == "incomplete"
    assert set(result["arms"]) == set(groups) and not result["training"]
