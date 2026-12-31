"""Synthetic factor, transfer split and control checks. No simulator access."""

import pytest

from scripts import run_minigrid_turn_transfer as study
from src.adapters.minigrid_exit_coordinates import components
from src.adapters.minigrid_exit_factors import AlignedRecall, FactorRecall, LocalRecall
from src.adapters.minigrid_exit_recall import ExitRecall
from src.adapters.minigrid_exit_reflection import reflect_context
from src.adapters.minigrid_exit_vision import ExitVision
from src.adapters.minigrid_return_gru import ReturnGRU


def backbone():
    policy = ReturnGRU(seed=69, association=True)
    return ExitRecall(ExitVision(policy, seed=69, rich=True), seed=69, anchored=True)


def test_crossed_orders_recombine_seen_upright_components():
    torch = pytest.importorskip("torch")
    a, b = study.CROSSED
    assert study.seen(a) == {"LRL", "LRR", "RRL"}
    assert study.seen(b) == {"RLR", "RLL", "LLR"}
    assert study.seen(a).isdisjoint(study.seen(b))
    assert sorted(study.selected(a) + study.selected(b)) == list(range(32))
    for split in (a, b):
        indices = study.selected(split)
        assert len(indices) == 16
        assert sum(study.TRAIN[i][0].swap_keys for i in indices) == 8
        # Four episodes per camera channel, in the declared TRAIN order.
        signals = torch.eye(8)[[i // 4 for i in indices]]
        data = components(signals)
        assert [set(col) for col in data.T.tolist()] == [
            {0, 1},
            {0, 1},
            {-1, 1},
            {-1, 0, 1},
            {-1, 0, 1},
        ]
        assert (
            len(
                [
                    room
                    for _, room, _ in study.PROBES
                    if study.pattern(room) not in study.seen(split)
                ]
            )
            == 32
        )


@pytest.mark.parametrize(
    "head,capacity", [(FactorRecall, 7248), (LocalRecall, 1872), (AlignedRecall, 1872)]
)
def test_empty_state_reflection_and_sequence_match_online(head, capacity):
    torch = pytest.importorskip("torch")
    model = head(backbone(), seed=69)
    assert sum(p.numel() for p in model.extra) == capacity
    g = torch.Generator().manual_seed(123)
    with torch.no_grad():
        model.read.normal_(generator=g)
        frames = torch.zeros(8, 64, 8)
        frames[:, 1] = torch.eye(8)
        contexts = torch.arange(64).repeat(8, 1)
        scores, memory = model._residual(frames, contexts)
        assert scores[:, 0].count_nonzero() == 0 and scores[:, 1:].abs().max() > 0
        mirror, _ = model._residual(
            frames[..., [2, 3, 0, 1, 6, 7, 4, 5]], reflect_context(contexts)
        )
        torch.testing.assert_close(mirror, scores[..., [1, 0, 2, 3, 4, 5, 6]])
        state = None
        for t in range(64):
            online, state = model._residual(frames[:, t : t + 1], contexts[:, t : t + 1], state)
            torch.testing.assert_close(online, scores[:, t : t + 1])
        torch.testing.assert_close(memory, state)
        empty, _ = model._residual(torch.zeros_like(frames), contexts)
        assert not empty.count_nonzero()


def test_alignment_changes_view_without_changing_the_stored_observation():
    torch = pytest.importorskip("torch")
    ref = backbone()
    fixed = LocalRecall(ref, seed=72)
    aligned = AlignedRecall(ref, seed=72)
    assert fixed.digest() == aligned.digest()
    x = torch.zeros(2, 4, 8)
    x[0, 0, 0] = 1
    x[1, 0, 1] = 1
    # Differing passage pixels at a corner, matching pixels after turning west.
    contexts = torch.tensor([[5, 61, 61, 5]] * 2)
    stored = components(x).cumsum(1)
    current = aligned._features(stored, contexts)
    assert torch.equal(current[0, 0], current[1, 0])
    assert current[:, 1, 3].tolist() == [1, -1]
    assert fixed._features(stored, contexts)[:, 1, 3].tolist() == [0, 0]
    assert torch.equal(current[:, 0], current[:, -1])
    assert torch.equal(stored[:, 0], stored[:, -1])
    with torch.no_grad():
        for model in (fixed, aligned):
            _, memory = model._residual(x, contexts)
            assert torch.equal(memory, stored[:, -1:])


def test_factor_protocol_work_and_early_abort(monkeypatch):
    protocol = study.describe(factors=True)
    assert study.describe()["study"] == "R4.2-648"
    assert protocol["study"] == "R4.2-651"
    runs = [
        study.modes_for(s, n, factors=True)
        for s in protocol["partitions"]
        for n in protocol["heads"]
    ]
    assert len(runs) == 28 and sum(map(len, runs)) == 36
    limits = protocol["limits"]
    assert limits["resets"] == 72 + 12 * 64 * 36
    assert limits["steps"] == 16 * limits["resets"]
    assert limits["updates"] == 12 * (768 + 28 * 192)

    def stop():
        raise RuntimeError("stop before episodes")

    monkeypatch.setattr(study, "require_torch", stop)
    report = study.run(factors=True)
    assert report["status"] == "incomplete" and "scores" not in report
    assert "stop before episodes" in report["reason"]
    assert report["protocol"] == protocol
