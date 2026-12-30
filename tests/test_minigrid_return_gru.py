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


@pytest.mark.parametrize("flag", [1, None, "yes"])
def test_association_option_requires_boolean_before_torch_import(flag):
    with pytest.raises(ValueError, match="association"):
        ReturnGRU(association=flag)


def test_association_starts_at_zero_with_matched_shared_parameters(torch):
    before = torch.get_rng_state().clone()
    control = ReturnGRU()
    model = ReturnGRU(association=True)
    assert model._association is not None
    assert torch.equal(torch.get_rng_state(), before)
    assert control.digest() == control.shared_digest() == model.shared_digest()
    assert model.digest() != control.digest()
    assert model.parameter_count == control.parameter_count + 12 * 12 * 7
    assert model._association.bias is None
    assert not model._association.weight.any()
    frames = torch.tensor(
        [[public_features(obs) for obs in (BLUE, RED, BLUE)]], dtype=torch.float32, device="cpu"
    )
    assert torch.equal(model._forward(frames)[0], control._forward(frames)[0])
    original = model.digest()
    with torch.no_grad():
        model._association.weight.add_(1.0)
    assert model.digest() != original
    assert model.shared_digest() == control.digest()


def test_association_uses_exclusive_episode_history_and_scheduled_colors(torch):
    model = ReturnGRU(association=True)
    assert model._association is not None
    left_red = frame(2, 6, 5, 0)
    opened = frame(3, 5, 4, 5)
    episodes = (((BLUE, 2, 0.0), (left_red, 1, 0.0), (opened, 5, 1.0)), ((RED, 0, -1.0),))
    batches = []
    handle = model._association.register_forward_pre_hook(
        lambda module, args: batches.append(args[0].clone())
    )
    report = model.fit(episodes, lambda: None, balance_colors=True)
    handle.remove()
    assert report["updates"] == len(batches) == 96
    for i, batch in enumerate(batches):
        ball, key = (1, 2) if i % 2 else (0, 3)
        expected = torch.zeros_like(batch)
        expected[0, 1, 12 * ball + key] = 1
        expected[0, 2, 12 * ball + 11] = 1
        expected[0, 2, 12 * key + 11] = 1
        assert torch.equal(batch, expected)
    weight = model._association.weight
    assert weight.any() and torch.isfinite(weight).all()
    assert model._optimizer.state[weight]["step"].item() == 96


def test_association_streaming_matches_batch_and_resets_both_memories(torch):
    model = ReturnGRU(association=True)
    assert model._association is not None
    observations = (BLUE, BLUE, BLANK, frame(4, 6, 5, 0), frame(3, 6, 5, 2))
    frames = torch.tensor(
        [[public_features(obs) for obs in observations]], dtype=torch.float32, device="cpu"
    )
    with torch.no_grad():
        # Nonzero weights make an omitted history term or incorrect scale observable.
        model._association.weight.copy_(
            torch.arange(7 * 144, dtype=torch.float32, device="cpu").view(7, 144) / 1000
        )
        sequence, _ = model._gru(frames)
        baseline = model._head(sequence)
        batch, final = model._forward(frames)
        state = None
        for i, obs in enumerate(observations):
            logits, _ = model._forward(frames[:, i : i + 1], state)
            previous = frames[:, :i].sum(dim=1)
            product = torch.outer(previous[0], frames[0, i]).flatten()
            expected = baseline[0, i] + 4 * (model._association.weight @ product)
            torch.testing.assert_close(batch[0, i], expected)
            torch.testing.assert_close(logits[0, 0], expected)
            action, state = model.act(obs, state)
            assert action == int(expected.argmax().item())
            assert state[1].device.type == "cpu" and not state[1].requires_grad
            assert torch.equal(state[1], previous[:, None] + frames[:, i : i + 1])
        assert state is not None
        for actual, reference in zip(state, final, strict=True):
            torch.testing.assert_close(actual, reference)
        _, reset = model.act(observations[-1], None)
        assert torch.equal(reset[1], frames[:, -1:])
        assert torch.equal(reset[0], model._gru(frames[:, -1:])[1])
        with pytest.raises(ValueError, match="nonfinite"):
            model.act(BLANK, (reset[0], torch.full_like(reset[1], float("nan"))))


@pytest.mark.parametrize("bad", [0, 1, None, "false"])
def test_gru_context_requires_exclusive_boolean_mode(bad):
    with pytest.raises(ValueError, match="gru_context"):
        ReturnGRU(gru_context=bad)
    with pytest.raises(ValueError, match="mutually exclusive"):
        ReturnGRU(association=True, gru_context=True)


def test_matched_control_shares_initial_weights_and_trains_residual(torch):
    before = torch.get_rng_state().clone()
    association = ReturnGRU(seed=67, association=True)
    control = ReturnGRU(seed=67, gru_context=True)
    assert torch.equal(before, torch.get_rng_state())
    assert association.digest() == control.digest()
    assert association.parameter_count == control.parameter_count == 5655
    assert control._association is not None and control._association.bias is None
    weight = control._association.weight
    assert weight.shape == (7, 144) and weight.requires_grad and not weight.any()
    frames = torch.tensor(
        [[public_features(obs) for obs in (BLUE, BLANK, RED)]], dtype=torch.float32, device="cpu"
    )
    assert torch.equal(association._forward(frames)[0], control._forward(frames)[0])
    episodes = (((BLUE, 2, 0.0), (BLANK, 2, 0.0), (frame(2, 6, 5, 0), 1, 0.5)),)
    report = control.fit(episodes, lambda: None, balance_colors=True)
    assert report["updates"] == control.updates == control.updates_attempted == 96
    assert weight.any() and torch.isfinite(weight).all()
    assert control._optimizer.state[weight]["step"].item() == 96
    assert control.digest() != association.digest()


def test_gru_context_uses_previous_hidden_across_chunks_and_steps(torch):
    model = ReturnGRU(gru_context=True)
    assert model._association is not None
    observations = (BLUE, RED, BLANK, frame(2, 6, 5, 0), frame(3, 6, 5, 0))
    frames = torch.tensor(
        [[public_features(obs) for obs in observations]], dtype=torch.float32, device="cpu"
    )
    frames = torch.cat((frames, frames.flip(1)), dim=0)
    with torch.no_grad():
        model._association.weight.copy_(
            torch.arange(7 * 144, dtype=torch.float32, device="cpu").view(7, 144) / 1000
        )
        sequence, state = model._gru(frames)
        # Build the expected context per timestep, independently of chunk boundaries.
        expected = model._head(sequence)
        for row in range(len(frames)):
            for step in range(1, len(observations)):
                product = torch.outer(sequence[row, step - 1, :12], frames[row, step])
                expected[row, step] += 4 * (model._association.weight @ product.flatten())
        batch, final = model._forward(frames)
        torch.testing.assert_close(batch, expected)
        torch.testing.assert_close(final, state)
        prefix, carried = model._forward(frames[:, :3])
        suffix, end = model._forward(frames[:, 3:], carried)
        torch.testing.assert_close(torch.cat((prefix, suffix), dim=1), batch)
        torch.testing.assert_close(end, state)

        memory = None
        for index, observation in enumerate(observations):
            logits, _ = model._forward(frames[:1, index : index + 1], memory)
            torch.testing.assert_close(logits[0, 0], expected[0, index])
            action, memory = model.act(observation, memory)
            assert action == int(expected[0, index].argmax().item())
            assert memory.shape == (1, 1, 32) and not memory.requires_grad
        torch.testing.assert_close(memory, state[:, :1])
        _, reset = model.act(observations[-1], None)
        torch.testing.assert_close(reset, model._gru(frames[:1, -1:])[1])
        with pytest.raises(ValueError, match="nonfinite"):
            model.act(BLANK, torch.full_like(reset, float("nan")))


def test_context_residual_backpropagates_into_earlier_gru_steps(torch):
    model = ReturnGRU(gru_context=True)
    assert model._association is not None
    with torch.no_grad():
        model._head.weight.zero_()
        model._association.weight.fill_(1.0)
    frames = torch.tensor(
        [[public_features(obs) for obs in (BLUE, RED, BLUE)]],
        dtype=torch.float32,
        device="cpu",
        requires_grad=True,
    )
    logits, _ = model._forward(frames)
    logits[0, 1, 0].backward()
    assert frames.grad[0, 0].abs().sum() > 0
    assert not frames.grad[0, 2].any()
    assert model._gru.weight_ih_l0.grad.abs().sum() > 0
