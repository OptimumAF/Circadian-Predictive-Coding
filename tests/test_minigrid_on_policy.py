"""Synthetic trajectories for the on-policy MiniGrid GRU and its frozen twin."""

from dataclasses import replace

import numpy as np
import pytest

from src.adapters.minigrid_on_policy import OnPolicyGRU
from src.adapters.minigrid_return_gru import ReturnGRU, public_features
from src.core.demonstration_episode import DemonstrationTransition
from src.core.policy_gradient_episode import PolicyGradientEpisode

BLANK = (-1.0,) * 148
BLUE = BLANK[:60] + (0.2, -0.2, -1.0) + BLANK[63:]


def _episode(policy, *, reward=0.5, ending="terminal"):
    session = policy.start_episode()
    frames = (BLUE, BLANK, BLANK)
    transitions = tuple(
        DemonstrationTransition(
            i,
            frames[i],
            i + 1,
            reward if i else 0.0,
            frames[i + 1],
            i == 1 and ending == "terminal",
            7,
        )
        for i in (0, 1)
    )
    probabilities = tuple(
        tuple(session.predict(np.array([frame], dtype=np.float64))[0].tolist())
        for frame in frames[:2]
    )
    return PolicyGradientEpisode("two", "A", "train", transitions, probabilities, ending, 7)


def test_forks_keep_greedy_actions_and_own_their_parameters_and_memory(torch):
    warm = ReturnGRU()
    warm.fit((((BLUE, 1, 0.5), (BLANK, 2, 0.0)),), lambda: None)
    initial = warm.digest()
    policy = OnPolicyGRU(warm, learn=True)
    frozen = OnPolicyGRU(warm, learn=False)
    assert policy.parameter_count == frozen.parameter_count == 4647
    assert policy.digest() == frozen.digest() == initial
    assert policy.snapshot_state() != frozen.snapshot_state()
    session = policy.start_episode()
    before = session.snapshot_state()
    assert policy.snapshot_state() == before
    memory = fork_memory = None
    for frame in (BLUE, BLANK):
        action, memory = warm.act(frame, memory)
        probabilities = session.predict(np.array([frame]))
        assert probabilities.dtype == np.float64 and probabilities.shape == (1, 7)
        assert (probabilities > 0).all() and probabilities.sum() == pytest.approx(1.0)
        choice, fork_memory = policy.act(frame, fork_memory)
        assert action == probabilities.argmax() == choice
        assert torch.equal(
            torch.from_numpy(probabilities[0]), warm._head(memory)[0, 0].double().softmax(-1)
        )
    assert session.completed_steps == 2 and session.snapshot_state() == before
    episode = _episode(policy)
    learned = policy.update(episode, before, lambda: None)
    zero_rate = frozen.update(episode, frozen.snapshot_state(), lambda: None)
    assert learned == zero_rate
    assert policy.digest() != initial == frozen.digest() == warm.digest()
    assert all(p.grad is None for arm in (policy, frozen) for p in arm._parameters)
    assert session.snapshot_state() == before
    assert np.array_equal(session.predict(np.array([BLANK])), _third_step(frozen))
    assert policy.start_episode().completed_steps == 0


def _third_step(policy):
    session = policy.start_episode()
    session.predict(np.array([BLUE]))
    session.predict(np.array([BLANK]))
    return session.predict(np.array([BLANK]))


def test_update_matches_independent_full_sequence_gradient_and_summed_scores(torch):
    warm = ReturnGRU()
    policy = OnPolicyGRU(warm, learn=True)
    episode = _episode(policy)
    # A single reward at index one weights both action scores by .95 times that reward.
    frames = torch.tensor([[public_features(f) for f in (BLUE, BLANK)]], dtype=torch.float32)
    sequence, _ = warm._gru(frames)
    logs = warm._head(sequence).double().log_softmax(-1)
    expected = -0.475 * (logs[0, 0, 1] + logs[0, 1, 2])
    gradients = torch.autograd.grad(expected, warm._parameters)
    expected_norm = torch.linalg.vector_norm(torch.cat([g.double().flatten() for g in gradients]))
    before = policy.snapshot_state()
    guards = []
    receipt = policy.update(episode, before, lambda: guards.append(policy.updates_attempted))
    assert guards == [0]
    assert receipt["loss"] == pytest.approx(expected.item(), abs=1e-7)
    assert receipt["grad_norm"] == pytest.approx(expected_norm.item(), abs=1e-7)
    assert policy.updates == policy.updates_attempted == 1
    for actual, original, gradient in zip(
        policy._parameters, warm._parameters, gradients, strict=True
    ):
        torch.testing.assert_close(actual, original - 0.05 * gradient, atol=3e-8, rtol=0)
    with pytest.raises(ValueError, match="stale"):
        policy.update(episode, before, lambda: None)


def test_refuse_drift_probe_and_corrupt_records_before_work(torch):
    policy = OnPolicyGRU(ReturnGRU(), learn=True)
    episode = _episode(policy)
    before = policy.snapshot_state()
    for change in (
        {"role": "probe_test"},
        {"context": "D"},
        {"context": "G_train"},
        {"context": "E-blue"},
        {"role": "probe_train"},
        {"role": "final_test"},
    ):
        with pytest.raises(ValueError, match="TRAIN"):
            policy.update(replace(episode, **change), before, lambda: pytest.fail("guard called"))
    illegal = _episode(policy, reward=0.0, ending="illegal_action")
    with pytest.raises(ValueError, match="TRAIN"):
        policy.update(illegal, before, lambda: pytest.fail("guard called"))
    drifted = replace(episode, behavior_probabilities=episode.behavior_probabilities[::-1])
    with pytest.raises(ValueError, match="probabilities"):
        policy.update(drifted, before, lambda: pytest.fail("guard called"))
    with pytest.raises(ValueError, match="stale"):
        policy.update(episode, bytearray(before), lambda: pytest.fail("guard called"))
    object.__setattr__(episode.transitions[-1], "reward", float("nan"))
    with pytest.raises(ValueError, match="reward"):
        policy.update(episode, before, lambda: pytest.fail("guard called"))
    assert policy.snapshot_state() == before


def test_prediction_validates_public_width_and_preserves_failed_counts(torch):
    policy = OnPolicyGRU(ReturnGRU(), learn=False)
    session = policy.start_episode()
    for invalid in (
        np.zeros((1, 147)),
        np.array([BLUE], dtype=np.float32),
        np.array([BLUE, BLANK]),
        np.full((1, 148), np.nan),
    ):
        with pytest.raises(ValueError):
            session.predict(invalid)
    assert session.completed_steps == 0
    for _ in range(16):
        session.predict(np.array([BLANK]))
    with pytest.raises(ValueError, match="budget"):
        session.predict(np.array([BLANK]))
    assert session.completed_steps == 16
    for kwargs in (dict(association=True), dict(gru_context=True)):
        with pytest.raises(ValueError, match="plain"):
            OnPolicyGRU(ReturnGRU(**kwargs), learn=False)
    with torch.no_grad():
        policy._parameters[0].fill_(float("inf"))
    with pytest.raises(ValueError, match="nonfinite"):
        policy.start_episode().predict(np.array([BLUE]))


def test_zero_reward_keeps_weights_and_spends_an_update_even_on_truncation(torch):
    policy = OnPolicyGRU(ReturnGRU(), learn=True)
    episode = _episode(policy, reward=0.0, ending="truncated")
    initial = policy.digest()
    before = policy.snapshot_state()
    report = policy.update(episode, before, lambda: None)
    assert report == {"loss": 0.0, "grad_norm": 0.0}
    assert policy.digest() == initial and policy.snapshot_state() != before
    with pytest.raises(ValueError, match="stale"):
        policy.update(episode, before, lambda: None)
    policy.updates_attempted = policy.updates = 64
    with pytest.raises(ValueError, match="budget"):
        policy.update(episode, policy.snapshot_state(), lambda: pytest.fail("guard called"))


def test_guard_and_failed_step_retain_costs(torch, monkeypatch):
    policy = OnPolicyGRU(ReturnGRU(), learn=True)
    episode = _episode(policy)
    initial = policy.snapshot_state()

    def stop():
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        policy.update(episode, initial, stop)
    assert policy.snapshot_state() == initial

    def change_rate():
        policy._optimizer.param_groups[0]["lr"] = 0.1

    with pytest.raises(ValueError, match="stale"):
        policy.update(episode, initial, change_rate)
    assert policy.updates_attempted == policy.updates == 0
    policy._optimizer.param_groups[0]["lr"] = 0.05
    monkeypatch.setattr(policy._optimizer, "step", stop)
    with pytest.raises(RuntimeError, match="stop"):
        policy.update(episode, initial, lambda: None)
    assert policy.updates_attempted == 1 and policy.updates == 0
    assert policy.snapshot_state() != initial
