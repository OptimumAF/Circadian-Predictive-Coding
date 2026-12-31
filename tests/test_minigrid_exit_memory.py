"""Exercise the sensor, learned repair and study boundary without native episodes."""

from types import SimpleNamespace

import pytest

from scripts import run_minigrid_exit_memory as study
from src.adapters.minigrid_exit_memory import EMPTY, ExitMemory, training_views
from src.adapters.minigrid_exit_sensor import sense_exit
from src.adapters.minigrid_exit_vision import ExitVision, exit_features
from src.adapters.minigrid_return_gru import ReturnGRU


def view(x, y):
    data = [-1.0] * 148
    for col in (2, 3, 4):
        index = (col * 7 + y) * 3
        data[index : index + 3] = [-0.2, 1.0, 1.0] if col == x else [-0.6, 1.0, -1.0]
    return tuple(data)


def demos():
    return tuple(((view(x, 4), 2, 0.0), (view(x, 5), int(x == 4), 0.5)) for x in (2, 4))


def test_views_keep_targets_and_reset_lag_for_every_replay():
    examples = training_views(demos(), lambda: None)
    assert len(examples) == 12
    assert all(lag == EMPTY for _, lag, _ in examples[::2])
    for i, bearing in enumerate(((1.0, 0.0), (0.0, 1.0))):
        decisions = examples[i * 6 + 1 : i * 6 + 6 : 2]
        assert [x[-2:] for x, _, _ in decisions] == [bearing, EMPTY, (1.0, 1.0)]
        assert all(lag == target == bearing for _, lag, target in decisions)
    with pytest.raises(ValueError, match="successful"):
        training_views((((view(2, 4), 2, -1.0),),), lambda: None)


def test_learning_recovers_bearings_without_changing_frozen_policy_or_state():
    torch = pytest.importorskip("torch")
    vision = ExitVision(ReturnGRU(seed=64, association=True), seed=64, rich=True)
    before = vision.digest()
    rng = torch.get_rng_state().clone()
    frame, history = [ExitMemory(vision, seed=64, history=flag) for flag in (False, True)]
    assert torch.equal(rng, torch.get_rng_state())
    assert frame.digest() == history.digest()
    examples = training_views(demos(), lambda: None)
    for model in (frame, history):
        assert sum(p.numel() for p in model.net.parameters()) == 322
        result = model.fit(examples, lambda: None)
        assert result["updates"] == model.updates_attempted == model.updates == 192
        with pytest.raises(ValueError, match="bounded"):
            model.fit(examples, lambda: None)
    assert vision.digest() == before
    assert all(p.grad is None for p in vision.head.parameters())
    for mode in ("obscured", "ambiguous", "no_preview"):
        for model in (frame, history):
            decisions = []
            for x in (2, 4):
                log: dict = {}
                policy = study.SensorPolicy(model, mode, log)
                _, hidden = policy.act(view(x, 4), None)
                action, (state, _) = policy.act(view(x, 5), hidden)
                _, reference = vision.act(view(x, 4), None)
                correct, expected = vision.act(view(x, 5), reference)
                assert all(torch.equal(a, b) for a, b in zip(state, expected, strict=True))
                decisions.append(log["feature_masks"][-1])
                if model.history and mode != "no_preview":
                    assert action == correct
                    assert decisions[-1] == study._mask(exit_features(view(x, 5), rich=True))
                else:
                    assert log["repair_inputs"][-1] >> 5 == 0
                policy.act(view(x, 5), None)
                assert log["repair_inputs"][-1] >> 5 == 0
            assert (decisions[0] != decisions[1]) == (model.history and mode != "no_preview")


def test_guard_interrupt_and_nonfinite_outputs_fail_closed():
    pytest.importorskip("torch")
    model = ExitMemory(ExitVision(ReturnGRU(), seed=64, rich=True), seed=64, history=True)
    before = model.digest()

    def stop():
        raise RuntimeError("limit")

    with pytest.raises(RuntimeError, match="limit"):
        model.fit(training_views(demos(), lambda: None), stop)
    assert model.updates_attempted == 0 and model.digest() == before
    model.net[-1].bias.detach().fill_(float("nan"))
    with pytest.raises(ValueError, match="nonfinite"):
        model.repair(sense_exit(view(2, 5), "ambiguous"), EMPTY)


def test_schedule_and_incomplete_report(monkeypatch):
    plan = study.describe()
    probes = plan["probes"]
    assert len(probes) == 64 and len(study.SHIFTED) == 32
    assert all(room.exit_column != 3 for _, room, _ in study.SHIFTED)
    assert len(study.vision.SEEDS) == 12 and "no_preview" not in plan["views"]
    assert plan["limits"]["updates"] == 12 * (384 + 192 + 2 * 192)
    assert plan["limits"]["resets"] == 32 + 24 * (64 + 3 * 32)
    monkeypatch.setattr(study, "require_torch", lambda: SimpleNamespace(get_num_threads=lambda: 2))
    result = study.run()
    assert result["status"] == "incomplete" and "OMP" in result["reason"]
    assert result["train_work"]["resets_attempted"] == 0
    assert all("scores" not in arm for arm in result["arms"].values())


def test_output_never_overwrites_existing_file(tmp_path):
    output = tmp_path / "existing.json"
    output.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        study.main(["--output", str(output)])
    assert output.read_bytes() == b"keep"
