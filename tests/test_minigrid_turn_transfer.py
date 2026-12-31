"""Verify the held-turn experiment without simulator calls."""

from collections import Counter

import pytest

from scripts import run_minigrid_turn_transfer as study
from src.adapters.minigrid_exit_recall import ExitRecall
from src.adapters.minigrid_exit_reflection import ReflectedRecall, reflect_context
from src.adapters.minigrid_exit_switchback import RouteRecall
from src.adapters.minigrid_exit_vision import ExitVision
from src.adapters.minigrid_return_gru import ReturnGRU


def test_partitions_cover_equal_work_and_hold_out_whole_orders():
    labels = {study.pattern(r) for _, r, _ in study.PROBES}
    assert labels == {"LRL", "RLR", "LLR", "RRL", "LRR", "RLL"}
    assert study.seen("coverage") == labels
    assert study.seen("left") == {"LRL", "LLR", "LRR"}
    assert study.seen("right") == {"RLR", "RRL", "RLL"}
    for first, second in (("left", "right"), ("alternating", "repeated")):
        assert study.seen(first).isdisjoint(study.seen(second))
        assert study.seen(first) | study.seen(second) == labels
        assert sorted(study.selected(first) + study.selected(second)) == list(range(32))
    for split in study.SPLITS:
        selected = [study.TRAIN[i] for i in study.selected(split)]
        assert len(selected) == 16
        assert all(r.spacing_role == "train" for r, c in selected)
        assert sum(r.swap_keys for r, c in selected) == 8
        assert Counter((r.geometry, c) for r, c in selected) == Counter(
            {(g, c): 4 for g in ("bend_train", "switch_train") for c in study.CUES}
        )
        new = [(r, c) for _, r, c in study.PROBES if study.pattern(r) not in study.seen(split)]
        assert len(new) == (0 if split == "coverage" else 32)
        assert all(r.spacing_role == "probe_test" and r.rotation == 0 for r, c in new)
    with pytest.raises(ValueError):
        study.selected("bad")


def test_reflection_mirrors_only_lateral_geometry_and_relative_heading():
    for i in range(64):
        j = reflect_context(i)
        assert reflect_context(j) == i
        assert j % 4 == i % 4
        assert j // 16 == (-(i // 16)) % 4
        assert (j // 4) % 4 == (0, 2, 1, 3)[(i // 4) % 4]


def test_shared_residual_is_equivariant_and_online_state_is_separate():
    torch = pytest.importorskip("torch")
    base = ExitRecall(ExitVision(ReturnGRU(seed=65), seed=65, rich=True), seed=65, anchored=True)
    model = ReflectedRecall(base, seed=65)
    original = RouteRecall(base, seed=65)
    assert original.digest() == model.digest()
    assert sum(p.numel() for p in model.extra) == sum(p.numel() for p in original.extra) == 7296
    g = torch.Generator().manual_seed(66)
    with torch.no_grad():
        model.read.normal_(generator=g)
        inputs = torch.zeros(8, 8, 8)
        inputs[:, 0] = torch.eye(8)
        contexts = torch.arange(64).view(8, 8)
        scores, memory = model._residual(inputs, contexts)
        reflected, _ = model._residual(
            inputs[..., [2, 3, 0, 1, 6, 7, 4, 5]], reflect_context(contexts)
        )
        torch.testing.assert_close(reflected, scores[..., [1, 0, 2, 3, 4, 5, 6]])
        assert scores.abs().max() > 0
        state = None
        for t in range(8):
            online, state = model._residual(inputs[:, t : t + 1], contexts[:, t : t + 1], state)
            torch.testing.assert_close(online, scores[:, t : t + 1])
        torch.testing.assert_close(memory, state)
        fresh, _ = model._residual(inputs[:, 1:], contexts[:, 1:])
        assert not fresh.count_nonzero()


def test_failure_breakdown_keeps_cases_before_the_junction():
    row = dict(
        correct_on_time=True,
        held_key=True,
        realigned=True,
        turned=True,
        second=True,
        reached=True,
        correct=True,
        total_return=0.1,
    )
    assert study._failure(row, True) == "success"
    for key, reason in (
        ("correct_on_time", "cue_or_timing"),
        ("realigned", "pickup_or_realignment"),
        ("turned", "first_corner"),
        ("second", "second_corner"),
        ("reached", "approach"),
        ("correct", "exit_choice"),
    ):
        assert study._failure(dict(row, **{key: False, "total_return": 0.0}), True) == reason
    assert study._failure(dict(row, second=False), False) == "success"


def test_work_and_failure_receipt(monkeypatch, tmp_path):
    limits = study.describe()["limits"]
    assert limits["resets"] == 72 + 12 * 64 * (10 + 4 * 2)
    assert limits["steps"] == limits["resets"] * 16
    assert limits["updates"] == 12 * (384 + 2 * 192 + 10 * 192)

    def abort():
        raise RuntimeError("before any native steps")

    monkeypatch.setattr(study, "require_torch", abort)
    receipt = study.run()
    assert receipt["status"] == "incomplete" and "scores" not in receipt
    assert "before any native steps" in receipt["reason"]
    p = tmp_path / "prior.json"
    p.write_text("keep")
    with pytest.raises(FileExistsError):
        study.main(["--output", str(p)])
    assert p.read_text() == "keep"
