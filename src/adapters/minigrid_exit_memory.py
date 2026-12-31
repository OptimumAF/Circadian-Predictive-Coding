"""Learn to restore diagonal door channels from a short public image history."""

from collections.abc import Callable
from hashlib import sha256
from typing import Any

from src.adapters.minigrid_exit_sensor import preview_features, sense_exit
from src.adapters.minigrid_exit_vision import EXTRA, ExitVision, exit_features
from src.adapters.minigrid_return_gru import Episode, Observation
from src.shared.torch_runtime import require_torch

UPDATES = 192
REPLAY = ("clear", "obscured", "ambiguous")
EMPTY = (0.0, 0.0)
Bits = tuple[float, ...]
Example = tuple[Bits, Bits, Bits]


def training_views(episodes: tuple[Episode, ...], guard: Callable[[], None]) -> tuple[Example, ...]:
    """Pair sensed inputs with clean pixel targets only on successful TRAIN traces."""
    if not 1 <= len(episodes) <= 24:
        raise ValueError("expected bounded demonstrations")
    examples = []
    for trace in episodes:
        if not 1 <= len(trace) <= 16 or not 0 < sum(r for _, _, r in trace) <= 1:
            raise ValueError("expected a successful demonstration")
        for mode in REPLAY:
            guard()
            previous = EMPTY
            for obs, _, _ in trace:
                sensed = sense_exit(obs, mode)
                current = exit_features(sensed, rich=True)[-EXTRA:]
                target = exit_features(obs, rich=True)[-2:]
                examples.append((current, previous, target))
                previous = preview_features(sensed)
    return tuple(examples)


class ExitMemory:
    """Only the five current exit bits and two lagged bits enter the repair network."""

    def __init__(self, vision: ExitVision, *, seed: int, history: bool) -> None:
        if (
            not vision.rich
            or type(history) is not bool
            or type(seed) is not int
            or not 0 <= seed < 2**63
        ):
            raise ValueError("expected rich policy, boolean history and nonnegative 63-bit seed")
        self.vision = vision
        self.history = history
        self.updates = self.updates_attempted = 0
        torch = require_torch()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.net = torch.nn.Sequential(
                torch.nn.Linear(EXTRA + 2, 32, dtype=torch.float32, device="cpu"),
                torch.nn.ReLU(),
                torch.nn.Linear(32, 2, dtype=torch.float32, device="cpu"),
            )

    def digest(self) -> str:
        h = sha256(self.vision.digest().encode("ascii"))
        for p in self.net.parameters():
            h.update(p.detach().contiguous().numpy().tobytes())
        return h.hexdigest()

    def _input(self, current: Bits, previous: Bits) -> Bits:
        return current[-EXTRA:] + (previous if self.history else EMPTY)

    def fit(self, examples: tuple[Example, ...], guard: Callable[[], None]) -> dict[str, float]:
        if self.updates_attempted or not 1 <= len(examples) <= 24 * 16 * len(REPLAY):
            raise ValueError("expected one bounded fit")
        torch = require_torch()
        inputs = torch.tensor(
            [self._input(x, lag) for x, lag, _ in examples], dtype=torch.float32, device="cpu"
        )
        targets = torch.tensor([y for _, _, y in examples], dtype=torch.float32, device="cpu")
        optimizer = torch.optim.Adam(self.net.parameters(), lr=0.03)
        losses = []
        for _ in range(UPDATES):
            guard()
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(self.net(inputs), targets)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite repair loss")
            losses.append(loss.item())
            loss.backward()
            if any(not torch.isfinite(p.grad).all() for p in self.net.parameters()):
                raise ValueError("nonfinite repair gradient")
            self.updates_attempted += 1
            optimizer.step()
            self.updates += 1
            if any(not torch.isfinite(p).all() for p in self.net.parameters()):
                raise ValueError("nonfinite repair parameters")
        return dict(
            examples=len(examples), updates=self.updates, loss_first=losses[0], loss_last=losses[-1]
        )

    def repair(self, sensed: Observation, previous: Bits) -> tuple[Bits, Bits]:
        """Apply both predictions on every frame, with no corruption flag or action gate."""
        torch = require_torch()
        frame = exit_features(sensed, rich=True)
        inputs = self._input(frame, previous)
        with torch.no_grad():
            logits = self.net(torch.tensor(inputs, dtype=torch.float32, device="cpu"))
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite bearing prediction")
            # Zero logit is probability 0.5 for each independent bit.
            bits = tuple(float(b) for b in (logits >= 0).tolist())
        return frame[:-2] + bits, inputs

    def step(self, sensed: Observation, hidden: Any) -> tuple[int, Any, Bits, Bits]:
        state, previous = (None, EMPTY) if hidden is None else hidden
        repaired, inputs = self.repair(sensed, previous)
        action, state = self.vision.act_features(repaired, state)
        preview = preview_features(sensed) if self.history else EMPTY
        return action, (state, preview), repaired, inputs
