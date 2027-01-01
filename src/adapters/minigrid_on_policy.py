"""A recurrent MiniGrid policy with one on-policy reward update per TRAIN episode."""

from collections.abc import Callable
from copy import deepcopy
from math import isfinite
from struct import pack
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.adapters.minigrid_return_gru import Observation, ReturnGRU, public_features
from src.core.minigrid_key_door import predefined_layouts
from src.core.policy_gradient_episode import (
    PolicyGradientEpisode,
    copy_policy_gradient_episode,
    policy_gradient_weights,
)
from src.shared.torch_runtime import require_torch


def _step(policy: ReturnGRU, frame: Observation, hidden: Any) -> tuple[Any, Any]:
    """Keep the exact one-frame forward path in both behavior and gradient replay."""
    torch = require_torch()
    features = torch.tensor([[public_features(frame)]], dtype=torch.float32, device="cpu")
    logits, state = policy._forward(features, hidden)
    states = state if isinstance(state, tuple) else (state,)
    if not torch.isfinite(logits).all() or any(not torch.isfinite(t).all() for t in states):
        raise ValueError("nonfinite recurrent prediction")
    return logits[0, 0].double(), state


class _Episode:
    def __init__(self, source: "OnPolicyGRU") -> None:
        self._policy = deepcopy(source)
        self._hidden = None
        self.completed_steps = 0

    def snapshot_state(self) -> bytes:
        return self._policy.snapshot_state()

    def predict(self, features: object) -> NDArray[np.float64]:
        if self.completed_steps >= 16:
            raise ValueError("episode prediction budget exhausted")
        if (
            type(features) is not np.ndarray
            or features.shape != (1, 148)
            or features.dtype != np.float64
        ):
            raise ValueError("expected one float64 public MiniGrid frame")
        torch = require_torch()
        with torch.no_grad():
            logits, state = _step(self._policy._model, tuple(features[0].tolist()), self._hidden)
            probabilities = logits.softmax(-1).numpy().reshape(1, 7)
        self._hidden = state
        self.completed_steps += 1
        return probabilities


class OnPolicyGRU:
    """Fork an explicitly matched #605 policy for fresh SGD or its zero-rate control."""

    def __init__(self, warm: ReturnGRU, *, learn: bool, history: str = "plain") -> None:
        if type(warm) is not ReturnGRU or type(learn) is not bool:
            raise ValueError("expected a ReturnGRU and a boolean learning switch")
        mode = "plain"
        if warm._association is not None:
            mode = "gru_context" if warm._gru_context else "association"
        if type(history) is not str or history != mode:
            raise ValueError(
                "history must match the warm policy (plain, association or gru_context)"
            )
        self._history = history
        torch = require_torch()
        self._model = deepcopy(warm)
        self._parameters = self._model._parameters
        if any(not torch.isfinite(p).all() for p in self._parameters):
            raise ValueError("nonfinite warm parameters")
        self.parameter_count = warm.parameter_count
        self._optimizer = torch.optim.SGD(self._parameters, lr=0.05 if learn else 0.0)
        self._model._optimizer = self._optimizer
        self._optimizer.zero_grad(set_to_none=True)
        self.updates_attempted = self.updates = 0

    def digest(self) -> str:
        return self._model.digest()

    def act(self, observation: Observation, hidden: Any) -> tuple[int, Any]:
        return self._model.act(observation, hidden)

    def snapshot_state(self) -> bytes:
        """Include the full fixed-shape weights and all state for momentum-free SGD."""
        rate = self._optimizer.param_groups[0]["lr"]
        header = pack("<dII", rate, self.updates_attempted, self.updates)
        # The two residual architectures can share every weight byte. Preserve plain receipts.
        if self._history != "plain":
            header = self._history.encode("ascii") + b"\0" + header
        return header + b"".join(p.detach().numpy().tobytes() for p in self._parameters)

    def start_episode(self) -> _Episode:
        return _Episode(self)

    def _verify_behavior(self, state: object) -> None:
        if type(state) is not bytes or state != self.snapshot_state():
            raise ValueError("stale behavior state")

    def update(
        self, episode: PolicyGradientEpisode, behavior_state: Any, guard: Callable[[], None]
    ) -> dict[str, float]:
        """Differentiate through the complete trajectory from a fresh zero state."""
        if self.updates_attempted >= 64:
            raise ValueError("on-policy update budget exhausted")
        self._verify_behavior(behavior_state)
        owned = copy_policy_gradient_episode(episode)
        if (
            owned.role != "train"
            or owned.context not in {room.context for room in predefined_layouts()[:3]}
            or owned.num_classes != 7
            or owned.termination == "illegal_action"
        ):
            raise ValueError("expected a complete seven-action MiniGrid TRAIN episode")
        weights = policy_gradient_weights(owned, discount=0.95)
        torch = require_torch()
        hidden = None
        terms = []
        for step, logged, weight in zip(
            owned.transitions, owned.behavior_probabilities, weights, strict=True
        ):
            logits, hidden = _step(self._model, step.observation, hidden)
            if tuple(logits.detach().softmax(-1).tolist()) != logged:
                raise ValueError("behavior probabilities differ from replay")
            terms.append(-weight * logits.log_softmax(-1)[step.action])
        loss = torch.stack(terms).sum()
        if not isfinite(loss.item()):
            raise ValueError("nonfinite on-policy loss")
        self._optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.linalg.vector_norm(
            torch.cat([p.grad.double().flatten() for p in self._parameters])
        )
        if not isfinite(norm.item()):
            raise ValueError("nonfinite on-policy gradient")
        guard()
        self._verify_behavior(behavior_state)
        self.updates_attempted += 1
        self._optimizer.step()
        self._optimizer.zero_grad(set_to_none=True)
        if any(not torch.isfinite(p).all() for p in self._parameters):
            raise ValueError("nonfinite on-policy parameters")
        self.updates += 1
        return {"loss": loss.item(), "grad_norm": norm.item()}
