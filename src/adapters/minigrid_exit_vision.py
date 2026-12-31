"""Fit an additive visual action head on a fixed recurrent MiniGrid policy."""

from collections.abc import Callable
from hashlib import sha256
from typing import Any

from src.adapters.minigrid_return_gru import (
    Episode,
    FEATURES,
    Observation,
    ReturnGRU,
    public_features,
)
from src.core.minigrid_key_door import _public_image
from src.shared.torch_runtime import require_torch

UPDATES = 192
EXTRA = 5


def exit_features(observation: Observation, *, rich: bool) -> tuple[float, ...]:
    """Public egocentric pixels only. No layout, stage, time or remembered cue."""
    original = public_features(observation)
    if not rich:
        return original + (0.0,) * EXTRA
    image = _public_image(observation)
    closed = (image[:, :, 0] == 4) & (image[:, :, 2] != 0)
    # Pool each half-row to retain bearing when the door is more than one cell off center.
    return original + (
        float(image[3, 5, 0] == 2),
        float(closed[2, 6]),
        float(closed[4, 6]),
        float(closed[:3, 5].any()),
        float(closed[4:, 5].any()),
    )


class ExitVision:
    """A frame-only residual. Only the frozen base carries state between actions."""

    def __init__(self, policy: ReturnGRU, *, seed: int, rich: bool) -> None:
        if type(rich) is not bool or type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("expected boolean vision mode and nonnegative 63-bit seed")
        self.policy = policy
        self.rich = rich
        torch = require_torch()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.head = torch.nn.Sequential(
                torch.nn.Linear(
                    FEATURES + EXTRA, 32, bias=False, dtype=torch.float32, device="cpu"
                ),
                torch.nn.ReLU(),
                torch.nn.Linear(32, 7, bias=False, dtype=torch.float32, device="cpu"),
            )
            torch.nn.init.zeros_(self.head[-1].weight)
        self.updates = self.updates_attempted = 0

    def digest(self) -> str:
        h = sha256(self.policy.digest().encode("ascii"))
        for p in self.head.parameters():
            h.update(p.detach().contiguous().numpy().tobytes())
        return h.hexdigest()

    def _frames(self, observations: list[Observation]) -> Any:
        torch = require_torch()
        return torch.tensor(
            [exit_features(obs, rich=self.rich) for obs in observations],
            dtype=torch.float32,
            device="cpu",
        )

    def fit(
        self, episodes: tuple[Episode, ...], guard: Callable[[], None]
    ) -> dict[str, int | float]:
        """Cache the base scores under separate zero-state rollouts of successful TRAIN traces."""
        if self.updates_attempted or not 1 <= len(episodes) <= 24:
            raise ValueError("expected one bounded fit")
        torch = require_torch()
        frames, scores = [], []
        actions: list[int] = []
        with torch.no_grad():
            for trace in episodes:
                guard()
                if not 1 <= len(trace) <= 16 or not 0 < sum(r for _, _, r in trace) <= 1:
                    raise ValueError("expected a successful demonstration")
                if any(type(a) is not int or not 0 <= a < 7 for _, a, _ in trace):
                    raise ValueError("expected native actions")
                batch = self._frames([obs for obs, _, _ in trace])
                logits, _ = self.policy._forward(batch[None, :, :FEATURES])
                frames.append(batch)
                scores.append(logits[0])
                actions.extend(a for _, a, _ in trace)
        inputs = torch.cat(frames)
        frozen = torch.cat(scores)
        targets = torch.tensor(actions, dtype=torch.long, device="cpu")
        optimizer = torch.optim.Adam(self.head.parameters(), lr=0.03)
        losses = []
        for _ in range(UPDATES):
            guard()
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(frozen + self.head(inputs), targets)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite visual loss")
            losses.append(loss.item())
            loss.backward()
            if any(not torch.isfinite(p.grad).all() for p in self.head.parameters()):
                raise ValueError("nonfinite visual gradient")
            self.updates_attempted += 1
            optimizer.step()
            self.updates += 1
            if any(not torch.isfinite(p).all() for p in self.head.parameters()):
                raise ValueError("nonfinite visual parameters")
        return dict(
            transitions=len(actions),
            updates=self.updates,
            loss_first=losses[0],
            loss_last=losses[-1],
        )

    def act(self, observation: Observation, hidden: Any) -> tuple[int, Any]:
        return self.act_features(exit_features(observation, rich=self.rich), hidden)

    def act_features(self, features: tuple[float, ...], hidden: Any) -> tuple[int, Any]:
        logits, state = self.score_features(features, hidden)
        return int(logits.argmax(-1).item()), state

    def score_features(self, features: tuple[float, ...], hidden: Any) -> tuple[Any, Any]:
        """Expose the seven frozen action scores for additive learning."""
        torch = require_torch()
        with torch.no_grad():
            frame = torch.tensor([features], dtype=torch.float32, device="cpu")
            scores, state = self.policy._forward(frame[None, :, :FEATURES], hidden)
            logits = scores[0] + self.head(frame)
            states = state if isinstance(state, tuple) else (state,)
            if not torch.isfinite(logits).all() or any(not torch.isfinite(t).all() for t in states):
                raise ValueError("nonfinite exit policy")
            return logits[0], state
