"""Opt-in reward credit truncation for an exclusively owned recurrent learner.

Accept one complete on-policy TRAIN trajectory for one staged update. Expose
only a loss diagnostic after validation and commit. Collection, release,
budget admission, replay and evaluation remain the caller's responsibility.
"""

from typing import Any

import numpy as np

from src.adapters.torch_recurrent_learner import (
    TorchRecurrentLearner,
    TorchRecurrentSnapshot,
    _capture,
    _count,
    _features,
    _forward,
    _probabilities,
    _restore,
    _snapshot,
)
from src.adapters.torch_recurrent_reward import _reward_loss, _same_snapshot
from src.core.learner_ports import TrainingDiagnostic
from src.core.policy_gradient_episode import (
    PolicyGradientEpisode,
    copy_policy_gradient_episode,
    policy_gradient_weights,
)
from src.core.legal_policy_gradient import (
    LegalPolicyGradientEpisode,
    copy_legal_policy_gradient_episode,
    condition_action_probabilities,
)
from src.shared.torch_runtime import require_torch

TORCH_RECURRENT_TRUNCATED_REWARD_ID = "torch_recurrent_truncated_reward_logprob_sum_v1"
TORCH_RECURRENT_LEGAL_TRUNCATED_REWARD_ID = "torch_recurrent_legal_truncated_reward_logprob_sum_v1"


def train_truncated_reward_episode(
    learner: TorchRecurrentLearner,
    episode: PolicyGradientEpisode | LegalPolicyGradientEpisode,
    behavior_state: TorchRecurrentSnapshot,
    *,
    unroll: int,
    discount: float = 1.0,
) -> TrainingDiagnostic:
    """Cut only the recurrent derivative at interior boundaries; pay one episode update."""
    if type(unroll) is not int or not 1 <= unroll <= 16:
        raise ValueError("unroll must be a native integer in 1..16")
    if type(learner) is not TorchRecurrentLearner:
        raise ValueError("reward updates require an exact TorchRecurrentLearner")
    legal: LegalPolicyGradientEpisode | None = None
    if isinstance(episode, LegalPolicyGradientEpisode):
        legal = copy_legal_policy_gradient_episode(episode)
        owned = legal.episode
    else:
        owned = copy_policy_gradient_episode(episode)
    if owned.role != "train":
        raise ValueError("only train-role policy trajectories may train rewards")
    policy = learner.policy
    if (
        owned.num_classes != policy.num_classes
        or len(owned.transitions[0].observation) != policy.feature_dim
        or len(owned.transitions) > policy.max_episode_steps
    ):
        raise ValueError("reward trajectory geometry differs from bound policy")
    weights = policy_gradient_weights(owned, discount)
    expected = _snapshot(behavior_state)
    saved = learner.snapshot_state()
    if not _same_snapshot(saved, expected):
        raise ValueError("reward trajectory behavior checkpoint is stale or differs")
    updates, examples = saved.completed_updates + 1, saved.training_examples + len(weights)
    _count(updates, "completed_updates")
    _count(examples, "training_examples")
    features = _features(
        np.array([step.observation for step in owned.transitions], dtype=np.float64), policy
    )
    parameters, optimizer = _restore(saved)
    if unroll >= len(weights):
        # Preserve the exact full-horizon path, including its native operation order.
        loss = (
            _reward_loss(parameters, features, owned, weights, policy.hidden_dim)
            if legal is None
            else _reward_loss(parameters, features, owned, weights, policy.hidden_dim, legal=legal)
        )
    else:
        logits = _windowed_forward(parameters, features, policy.hidden_dim, unroll)
        loss = _loss_from_logits(logits, owned, weights, legal=legal)
    definition = (
        TORCH_RECURRENT_TRUNCATED_REWARD_ID
        if legal is None
        else TORCH_RECURRENT_LEGAL_TRUNCATED_REWARD_ID
    )
    diagnostic = TrainingDiagnostic(definition, float(loss.item()))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    _capture(parameters, optimizer, policy, updates, examples)
    # The staged full state is validated before any live state is published.
    learner._payload = (parameters, optimizer, updates, examples)
    return diagnostic


def _windowed_forward(
    parameters: dict[str, Any], features: Any, hidden_dim: int, unroll: int
) -> Any:
    """Keep every score attached to its window, without resetting numeric memory."""
    torch = require_torch()
    hidden = torch.zeros((1, hidden_dim), dtype=torch.float32, device="cpu")
    rows = []
    for start in range(0, len(features), unroll):
        if start:
            hidden = hidden.detach()
        stop = min(start + unroll, len(features))
        logits, hidden = _forward(parameters, features[start:stop], hidden)
        rows.append(logits)
    return torch.cat(rows, dim=0)


def _loss_from_logits(
    logits: Any,
    episode: PolicyGradientEpisode,
    weights: tuple[float, ...],
    *,
    legal: LegalPolicyGradientEpisode | None = None,
) -> Any:
    """Apply the baseline behavior checks and summed objective to all rows at once."""
    # Why: the frozen _reward_loss always starts a zero-state full forward.
    # Calling it per window would discard the carried state and restart the score clock.
    torch = require_torch()
    probabilities = _probabilities(logits)
    expected_raw = episode.behavior_probabilities if legal is None else legal.raw_probabilities
    if not np.allclose(probabilities, np.array(expected_raw), atol=1e-6, rtol=0.0):
        raise ValueError("recorded behavior probabilities differ from current policy")
    if legal is not None:
        current = tuple(
            condition_action_probabilities(tuple(float(p) for p in row), support)
            for row, support in zip(probabilities, legal.legal_actions, strict=True)
        )
        if any(
            row[step.action] <= 0 for row, step in zip(current, episode.transitions, strict=True)
        ) or not np.allclose(
            np.array(current), np.array(episode.behavior_probabilities), atol=1e-6, rtol=0.0
        ):
            raise ValueError("recorded conditional behavior differs from current public policy")
        mask = torch.zeros_like(logits, dtype=torch.bool)
        for row, support in enumerate(legal.legal_actions):
            mask[row, list(support)] = True
        logits = logits.masked_fill(~mask, float("-inf"))
        # Raw logits were checked above; -inf now represents excluded actions.
        # A public float32 underflow law that disagrees with this stable law is
        # refused, rather than silently repaired or assigned another distribution.
        conditional = torch.softmax(logits, dim=1)
        if not bool(torch.isfinite(conditional).all().item()) or not np.allclose(
            conditional.detach().cpu().numpy(),
            np.array(episode.behavior_probabilities),
            atol=1e-6,
            rtol=0.0,
        ):
            raise ValueError("recorded conditional behavior differs from masked native policy")
    actions = torch.tensor([step.action for step in episode.transitions], dtype=torch.int64)
    selected = torch.log_softmax(logits, dim=1)[torch.arange(len(weights)), actions]
    coefficients = torch.tensor(weights, dtype=torch.float32, device="cpu")
    # gamma^t G_t gives the discounted episodic-return estimator. Variable length
    # must not silently introduce a mean, advantage normalization or bootstrap.
    return -(coefficients * selected).sum()
