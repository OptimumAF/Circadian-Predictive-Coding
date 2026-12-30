"""CPU GRU for the fixed MiniGrid offline return-weighted imitation study.

Only public current frames enter the recurrent network. The caller owns TRAIN
selection, episode boundaries, probe state, and the resource guard.
"""

from collections.abc import Callable
from hashlib import sha256
from math import exp, isfinite
from typing import Any

from src.core.minigrid_key_door import _public_image
from src.shared.torch_runtime import require_torch

Observation = tuple[float, ...]
Episode = tuple[tuple[Observation, int, float], ...]
FEATURES = 12
UPDATES_PER_STAGE = 96


def public_features(observation: Observation) -> tuple[float, ...]:
    """Encode blue/red ball, keys at left/right/front/self, then closed/open door."""
    image = _public_image(observation)
    balls = image[:, :, 1][image[:, :, 0] == 6]
    features = [float(color in balls) for color in (2, 0)]
    for x, y in ((2, 6), (4, 6), (3, 5), (3, 6)):
        obj, key_color, _ = image[x, y]
        features.extend(float(obj == 5 and key_color == color) for color in (2, 0))
    obj, _, state = image[3, 5]
    # The neutral door starts locked. Both locked and unlocked-shut mean closed.
    features.extend((float(obj == 4 and state != 0), float(obj == 4 and state == 0)))
    return tuple(features)


def _batch(torch: Any, episodes: tuple[Episode, ...]) -> tuple[Any, Any, Any]:
    """Right padding has zero weight and follows every real recurrent output."""
    if not 1 <= len(episodes) <= 16 or any(not 1 <= len(trace) <= 16 for trace in episodes):
        raise ValueError("expected 1..16 episodes of 1..16 steps")
    shape = (len(episodes), max(map(len, episodes)))
    frames = torch.zeros((*shape, FEATURES), dtype=torch.float32, device="cpu")
    labels = torch.zeros(shape, dtype=torch.long, device="cpu")
    weights = torch.zeros(shape, dtype=torch.float32, device="cpu")
    for row, trace in enumerate(episodes):
        future = 0.0
        for step in reversed(range(len(trace))):
            observation, action, reward = trace[step]
            if type(action) is not int or not 0 <= action < 7:
                raise ValueError("expected a native action in 0..6")
            if type(reward) is not float or not isfinite(reward) or abs(reward) > 1:
                raise ValueError("expected a finite native reward in [-1, 1]")
            frames[row, step] = torch.tensor(
                public_features(observation), dtype=torch.float32, device="cpu"
            )
            labels[row, step] = action
            future = reward + 0.95 * future
            weights[row, step] = exp(4.0 * future)
    return frames, labels, weights


class ReturnGRU:
    """Carry learned weights and Adam moments across stages, leaving memory to the caller."""

    def __init__(self, *, seed: int = 61) -> None:
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("expected a nonnegative 63-bit model seed")
        torch = require_torch()
        # Seed only the CPU generator and restore its state on leaving construction.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self._gru = torch.nn.GRU(
                FEATURES, 32, batch_first=True, device="cpu", dtype=torch.float32
            )
            self._head = torch.nn.Linear(32, 7, device="cpu", dtype=torch.float32)
        self._parameters = [*self._gru.parameters(), *self._head.parameters()]
        self.parameter_count = sum(p.numel() for p in self._parameters)
        self._optimizer = torch.optim.Adam(self._parameters, lr=0.01)
        self.updates = 0
        self.updates_attempted = 0

    def digest(self) -> str:
        digest = sha256()
        for name, module in (("gru", self._gru), ("head", self._head)):
            for key, value in module.named_parameters():
                digest.update(f"{name}.{key}\0".encode("ascii"))
                digest.update(value.detach().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def fit(
        self,
        episodes: tuple[Episode, ...],
        guard: Callable[[], None],
        *,
        balance_colors: bool = False,
    ) -> dict[str, int | float]:
        """Fit one cumulative batch using all observed actions and native returns."""
        if type(balance_colors) is not bool:
            raise ValueError("balance_colors must be a bool")
        if self.updates_attempted + UPDATES_PER_STAGE > 384:
            raise ValueError("MiniGrid update budget exhausted")
        torch = require_torch()
        frames, labels, weights = _batch(torch, episodes)
        # A global relabeling preserves which key matches the cue on either side.
        # Alternate entire batches so the number of optimizer steps and frames is fixed.
        exchanged = (
            frames[..., [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 10, 11]] if balance_colors else frames
        )
        losses: list[float] = []
        for step in range(UPDATES_PER_STAGE):
            self._optimizer.zero_grad(set_to_none=True)
            sequence, _ = self._gru(exchanged if step % 2 else frames)
            logits = self._head(sequence)
            costs = torch.nn.functional.cross_entropy(
                logits.transpose(1, 2), labels, reduction="none"
            )
            loss = (weights * costs).sum() / weights.sum()
            if not isfinite(loss.item()):
                raise ValueError("nonfinite GRU loss")
            losses.append(loss.item())
            loss.backward()
            if any(not torch.isfinite(p.grad).all() for p in self._parameters):
                raise ValueError("nonfinite GRU gradient")
            guard()
            self.updates_attempted += 1
            self._optimizer.step()
            self.updates += 1
            if any(not torch.isfinite(p).all() for p in self._parameters):
                raise ValueError("nonfinite GRU parameters")
        return {
            "loss_first": losses[0],
            "loss_last": losses[-1],
            "transitions": sum(map(len, episodes)),
            "updates": len(losses),
        }

    def act(self, observation: Observation, hidden: Any) -> tuple[int, Any]:
        """One greedy action. Passing None starts from the all-zero GRU state."""
        torch = require_torch()
        with torch.no_grad():
            frame = torch.tensor(
                [[public_features(observation)]], device="cpu", dtype=torch.float32
            )
            output, next_hidden = self._gru(frame, hidden)
            logits = self._head(output)
            if not torch.isfinite(logits).all() or not torch.isfinite(next_hidden).all():
                raise ValueError("nonfinite GRU prediction")
            return int(logits.argmax(dim=-1).item()), next_hidden
