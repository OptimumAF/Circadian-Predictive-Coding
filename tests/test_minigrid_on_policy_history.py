"""Scripted public frames for the opt-in history policies and their frozen twins."""

from dataclasses import replace
from struct import pack
from typing import Any

import numpy as np
import pytest

from src.adapters.minigrid_on_policy import OnPolicyGRU
from src.adapters.minigrid_return_gru import ReturnGRU, public_features
from src.core.demonstration_episode import DemonstrationTransition
from src.core.policy_gradient_episode import PolicyGradientEpisode

BLANK = (-1.0,) * 148
BLUE = BLANK[:60] + (0.2, -0.2, -1.0) + BLANK[63:]
KEY = BLANK[:81] + (0.0, -0.2, -1.0) + BLANK[84:]


def _episode(policy):
    session = policy.start_episode()
    rows = tuple(tuple(session.predict(np.array([frame]))[0].tolist()) for frame in (BLUE, KEY))
    transitions = (
        DemonstrationTransition(0, BLUE, 1, 0.0, KEY, False, 7),
        DemonstrationTransition(1, KEY, 2, 0.5, BLANK, True, 7),
    )
    return PolicyGradientEpisode("history", "A", "train", transitions, rows, "terminal", 7)


def test_history_requires_explicit_matching_mode_and_tags_even_equal_weights(torch):
    plain = ReturnGRU()
    association = ReturnGRU(association=True)
    context = ReturnGRU(gru_context=True)
    old = pack("<dII", 0.05, 0, 0) + b"".join(
        p.detach().numpy().tobytes() for p in plain._parameters
    )
    assert OnPolicyGRU(plain, learn=True).snapshot_state() == old
    wrong: Any
    for warm, wrong in (
        (plain, "association"),
        (association, "gru_context"),
        (context, "association"),
        (association, "plain"),
        (context, "plain"),
        (plain, "unknown"),
        (plain, []),
    ):
        with pytest.raises(ValueError, match="history"):
            OnPolicyGRU(warm, learn=True, history=wrong)
    left = OnPolicyGRU(association, learn=True, history="association")
    right = OnPolicyGRU(context, learn=True, history="gru_context")
    assert left.parameter_count == right.parameter_count == 5655
    assert left.digest() == right.digest() == association.digest() == context.digest()
    assert left.snapshot_state() != right.snapshot_state()
    episode = _episode(left)
    assert episode.behavior_probabilities == _episode(right).behavior_probabilities
    with pytest.raises(ValueError, match="stale"):
        right.update(episode, left.snapshot_state(), lambda: pytest.fail("guard called"))
    assert right.updates_attempted == 0


@pytest.mark.parametrize("history", ["association", "gru_context"])
def test_history_replay_matches_full_sequence_gradient_and_zero_rate_control(torch, history):
    warm = ReturnGRU(**{history: True})
    # A nonzero residual makes the second score depend on the preceding GRU in gru_context.
    assert warm._association is not None
    with torch.no_grad():
        warm._association.weight[2, 2] = 0.125
    policy = OnPolicyGRU(warm, learn=True, history=history)
    control = OnPolicyGRU(warm, learn=False, history=history)
    initial = warm.digest()
    before = policy.snapshot_state()
    episode = _episode(policy)
    assert episode == _episode(policy) == _episode(control)
    assert policy.start_episode().snapshot_state() == before != control.snapshot_state()

    frames = torch.tensor([[public_features(f) for f in (BLUE, KEY)]], dtype=torch.float32)
    logits, _ = warm._forward(frames)
    scores = logits.double().log_softmax(-1)
    expected = -0.475 * (scores[0, 0, 1] + scores[0, 1, 2])
    gradients = torch.autograd.grad(expected, warm._parameters)
    norm = torch.linalg.vector_norm(torch.cat([g.double().flatten() for g in gradients]))

    first, second = episode.behavior_probabilities
    altered = (np.nextafter(second[0], 1.0).item(), *second[1:])
    with pytest.raises(ValueError, match="probabilities"):
        policy.update(
            replace(episode, behavior_probabilities=(first, altered)),
            before,
            lambda: pytest.fail("guard called"),
        )
    assert policy.snapshot_state() == before
    report = policy.update(episode, before, lambda: None)
    assert report == control.update(episode, control.snapshot_state(), lambda: None)
    assert report["loss"] == pytest.approx(expected.item(), abs=1e-7)
    assert report["grad_norm"] == pytest.approx(norm.item(), abs=1e-7)
    assert warm.digest() == control.digest() == initial != policy.digest()
    assert policy._model._association is not None
    assert not torch.equal(policy._model._association.weight, warm._association.weight)
    for actual, original, gradient in zip(
        policy._parameters, warm._parameters, gradients, strict=True
    ):
        torch.testing.assert_close(actual, original - 0.05 * gradient, atol=3e-8, rtol=0)
    with pytest.raises(ValueError, match="stale"):
        policy.update(episode, before, lambda: pytest.fail("guard called"))


@pytest.mark.parametrize("part", [0, 1])
def test_association_rejects_nonfinite_memory_even_with_finite_logits(torch, monkeypatch, part):
    policy = OnPolicyGRU(ReturnGRU(association=True), learn=True, history="association")
    session = policy.start_episode()
    forward = session._policy._model._forward

    def corrupt(frame, hidden):
        logits, states = forward(frame, hidden)
        states[part].fill_(float("nan"))
        return logits, states

    monkeypatch.setattr(session._policy._model, "_forward", corrupt)
    with pytest.raises(ValueError, match="nonfinite"):
        session.predict(np.array([BLUE]))
    assert session.completed_steps == 0 and session._hidden is None
