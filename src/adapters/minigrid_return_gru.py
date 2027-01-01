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
COLOR_EXCHANGE = (1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 10, 11)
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

    def __init__(
        self, *, seed: int = 61, association: bool = False, gru_context: bool = False
    ) -> None:
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("expected a nonnegative 63-bit model seed")
        if type(association) is not bool:
            raise ValueError("association must be a bool")
        if type(gru_context) is not bool:
            raise ValueError("gru_context must be a bool")
        if association and gru_context:
            raise ValueError("association and gru_context are mutually exclusive")
        self._gru_context = gru_context
        torch = require_torch()
        # Seed only the CPU generator and restore its state on leaving construction.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self._gru = torch.nn.GRU(
                FEATURES, 32, batch_first=True, device="cpu", dtype=torch.float32
            )
            self._head = torch.nn.Linear(32, 7, device="cpu", dtype=torch.float32)
            self._association = None
            if association or gru_context:
                self._association = torch.nn.Linear(
                    FEATURES * FEATURES, 7, bias=False, device="cpu", dtype=torch.float32
                )
                # Both policies start with identical logits for every history.
                torch.nn.init.zeros_(self._association.weight)
        self._parameters = [*self._gru.parameters(), *self._head.parameters()]
        if self._association is not None:
            self._parameters.extend(self._association.parameters())
        self.parameter_count = sum(p.numel() for p in self._parameters)
        self._optimizer = torch.optim.Adam(self._parameters, lr=0.01)
        self.updates = 0
        self.updates_attempted = 0

    def shared_digest(self) -> str:
        """Hash the GRU and original action head for paired initializations."""
        return self._digest(include_association=False)

    def digest(self) -> str:
        return self._digest(include_association=True)

    def _digest(self, *, include_association: bool) -> str:
        digest = sha256()
        modules = [("gru", self._gru), ("head", self._head)]
        if include_association and self._association is not None:
            modules.append(("association", self._association))
        for name, module in modules:
            for key, value in module.named_parameters():
                digest.update(f"{name}.{key}\0".encode("ascii"))
                digest.update(value.detach().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def _forward(self, frames: Any, hidden: Any = None) -> tuple[Any, Any]:
        """Use the same causal logits for padded training batches and individual steps."""
        if self._association is None:
            sequence, state = self._gru(frames, hidden)
            return self._head(sequence), state

        torch = require_torch()
        if self._gru_context:
            sequence, next_hidden = self._gru(frames, hidden)
            # Shift by one so the first frame in a chunk uses its incoming GRU state.
            initial = torch.zeros_like(frames[:, :1]) if hidden is None else hidden.transpose(0, 1)
            previous = torch.cat((initial[..., :FEATURES], sequence[:, :-1, :FEATURES]), dim=1)
        else:
            state, history = (None, torch.zeros_like(frames[:, :1])) if hidden is None else hidden
            sequence, state = self._gru(frames, state)
            # Prefixing the carried sum makes each product use strictly earlier steps.
            sums = torch.cat((history, frames), dim=1).cumsum(dim=1)
            previous = sums[:, :-1]
            next_hidden = (state, sums[:, -1:])
        products = previous.unsqueeze(-1) * frames.unsqueeze(-2)
        logits = self._head(sequence) + 4.0 * self._association(products.flatten(2))
        return logits, next_hidden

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
        exchanged = frames[..., list(COLOR_EXCHANGE)] if balance_colors else frames
        losses: list[float] = []
        for step in range(UPDATES_PER_STAGE):
            self._optimizer.zero_grad(set_to_none=True)
            logits, _ = self._forward(exchanged if step % 2 else frames)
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
        """One greedy action. Passing None resets both GRU and optional feature history."""
        torch = require_torch()
        with torch.no_grad():
            frame = torch.tensor(
                [[public_features(observation)]], device="cpu", dtype=torch.float32
            )
            logits, next_hidden = self._forward(frame, hidden)
            states = (
                (next_hidden,) if self._association is None or self._gru_context else next_hidden
            )
            if not torch.isfinite(logits).all() or any(not torch.isfinite(t).all() for t in states):
                raise ValueError("nonfinite GRU prediction")
            return int(logits.argmax(dim=-1).item()), next_hidden
