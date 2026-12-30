"""Synthetic public frames and rewards for the optional MiniGrid return policy."""

from math import exp, isfinite

import pytest

from src.adapters.minigrid_return_gru import ReturnGRU, public_features

BLANK = (-1.0,) * 148


def frame(x: int, y: int, obj: int, color: int, state: int = 0) -> tuple[float, ...]:
    values = list(BLANK)
    start = (x * 7 + y) * 3
    values[start : start + 3] = [2.0 * obj / 10 - 1, 2.0 * color / 5 - 1, float(state - 1)]
    return tuple(values)


BLUE = frame(2, 6, 6, 2)
RED = frame(2, 6, 6, 0)
BATCH = (((BLUE, 2, 0.0), (BLANK, 1, 0.5)), ((RED, 0, -1.0),))


def test_public_features_read_only_current_pixels() -> None:
    assert public_features(BLANK) == (0.0,) * 12
    for index, (x, y, obj) in enumerate(((2, 6, 6), (2, 6, 5), (4, 6, 5), (3, 5, 5), (3, 6, 5))):
        for offset, color in enumerate((2, 0)):
            expected = [0.0] * 12
            expected[index * 2 + offset] = 1.0
            assert public_features(frame(x, y, obj, color)) == tuple(expected)
    for state in (1, 2):
        assert public_features(frame(3, 5, 4, 5, state))[-2:] == (1.0, 0.0)
    assert public_features(frame(3, 5, 4, 5, 0))[-2:] == (0.0, 1.0)
    assert public_features(frame(3, 5, 2, 2)) == (0.0,) * 12


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def test_seeded_cpu_policy_preserves_rng_and_can_drop_memory(torch) -> None:
    before = torch.get_rng_state().clone()
    policy = ReturnGRU()
    assert policy.digest() == ReturnGRU(seed=61).digest()
    assert policy.digest() != ReturnGRU(seed=62).digest()
    assert torch.equal(torch.get_rng_state(), before)
    assert policy.parameter_count == 4647
    digest = policy.digest()
    action, blue = policy.act(BLUE, None)
    _, red = policy.act(RED, None)
    _, after_blue = policy.act(BLANK, blue)
    _, after_red = policy.act(BLANK, red)
    _, reset = policy.act(BLANK, None)
    assert 0 <= action < 7
    assert blue.shape == (1, 1, 32) and blue.device.type == "cpu"
    assert blue.dtype == torch.float32 and not blue.requires_grad
    assert not torch.equal(after_blue, after_red)
    assert torch.equal(reset, policy.act(BLANK, None)[1])
    assert policy.digest() == digest
    with pytest.raises(ValueError, match="nonfinite"):
        policy.act(BLANK, torch.full_like(blue, float("nan")))


def test_fit_matches_discounted_return_weighted_unpadded_loss(torch) -> None:
    policy = ReturnGRU()
    digest = policy.digest()
    expected = 0.0
    total = 0.0
    with torch.no_grad():
        for episode, returns in zip(BATCH, ((0.475, 0.5), (-1.0,)), strict=True):
            hidden = None
            for (observation, action, _), value in zip(episode, returns, strict=True):
                _, hidden = policy.act(observation, hidden)
                log_probs = policy._head(hidden).log_softmax(-1)
                expected -= exp(4 * value) * log_probs[0, 0, action].item()
                total += exp(4 * value)
    calls: list[int] = []
    report = policy.fit(BATCH, lambda: calls.append(policy.updates_attempted))
    assert report["loss_first"] == pytest.approx(expected / total, abs=1e-6)
    assert isfinite(report["loss_last"]) and report["loss_last"] < report["loss_first"]
    assert report["transitions"] == 3
    assert report["updates"] == policy.updates_attempted == policy.updates == 96
    assert calls == list(range(96))
    assert policy.digest() != digest
    policy.fit(BATCH, lambda: None)
    assert policy.updates == policy.updates_attempted == 192
    assert all(state["step"].item() == 192 for state in policy._optimizer.state.values())


def test_guard_and_failure_leave_observable_attempt_counts(torch, monkeypatch) -> None:
    policy = ReturnGRU()
    before = policy.digest()

    def stop() -> None:
        raise RuntimeError("guard")

    with pytest.raises(RuntimeError, match="guard"):
        policy.fit(BATCH, stop)
    assert policy.updates == policy.updates_attempted == 0
    assert policy.digest() == before
    monkeypatch.setattr(policy._optimizer, "step", stop)
    with pytest.raises(RuntimeError, match="guard"):
        policy.fit(BATCH, lambda: None)
    assert policy.updates_attempted == 1 and policy.updates == 0


@pytest.mark.parametrize("bad", [(), ((),), (((BLUE, 7, 0.0),),), (((RED, 0, float("nan")),),)])
def test_bad_batch_fails_before_update(torch, bad) -> None:
    policy = ReturnGRU()
    with pytest.raises(ValueError):
        policy.fit(bad, lambda: None)
    assert policy.updates_attempted == 0


@pytest.mark.parametrize("seed", [-1, True, 1.5, 2**63])
def test_invalid_initialization_seed_is_rejected_before_import(seed) -> None:
    with pytest.raises(ValueError, match="model seed"):
        ReturnGRU(seed=seed)


@pytest.mark.parametrize("balanced", [False, True])
def test_training_relabels_all_colors_together_on_alternate_updates(torch, balanced):
    policy = ReturnGRU()
    originals = [
        BLUE,
        frame(2, 6, 5, 0),
        frame(4, 6, 5, 2),
        frame(3, 5, 5, 0),
        frame(3, 6, 5, 2),
        frame(3, 5, 4, 5, 2),
        frame(3, 5, 4, 5),
    ]
    exchanged = [
        RED,
        frame(2, 6, 5, 2),
        frame(4, 6, 5, 0),
        frame(3, 5, 5, 2),
        frame(3, 6, 5, 0),
        *originals[-2:],
    ]
    episodes = (tuple((obs, i, 0.0) for i, obs in enumerate(originals)), ((RED, 1, -1.0),))
    seen = []
    policy._gru.register_forward_pre_hook(lambda module, args: seen.append(args[0].clone()))
    report = policy.fit(episodes, lambda: None, balance_colors=balanced)
    assert report["transitions"] == 8 and len(seen) == 96
    for i, batch in enumerate(seen):
        swap = balanced and i % 2
        expected = exchanged if swap else originals
        assert batch[0].tolist() == [list(public_features(obs)) for obs in expected]
        assert batch[1, 0].tolist() == list(public_features(BLUE if swap else RED))
        assert not batch[1, 1:].any()
    policy.act(RED, None)
    assert seen[-1][0, 0].tolist() == list(public_features(RED))
