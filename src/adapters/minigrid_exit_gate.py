"""Learn a single visual write from short demonstrations, without a test-time clock."""

from collections.abc import Callable
from hashlib import sha256
from typing import Any

from src.adapters.minigrid_exit_memory import Bits
from src.adapters.minigrid_exit_recall import ExitRecall
from src.adapters.minigrid_gate_pixels import gate_pixels
from src.adapters.minigrid_late_exit import LateRecall
from src.adapters.minigrid_late_view import LateView, split_late
from src.adapters.minigrid_return_gru import Episode, Observation
from src.shared.torch_runtime import require_torch

GATE_UPDATES = 96
INPUTS = 14 + 4 + 15 + 15
HIDDEN = 8
WAIT = 2


def targets(trace: Episode) -> list[int]:
    """Annotate TRAIN only. Between the three navigation turns, the longer
    forward run approaches the exit choice. Label its onset with that choice.
    """
    actions = [a for _, a, _ in trace]
    turns = [i for i, a in enumerate(actions) if a in (0, 1)]
    if len(turns) != 5 or actions.count(3) != 1 or not turns[0] < actions.index(3) < turns[1]:
        raise ValueError("expected a short successful TRAIN route")
    first, middle, last = turns[-3:]
    runs = [(first + 1, middle), (middle + 1, last)]
    if sorted(actions[a:b] for a, b in runs) != [[2], [2, 2]]:
        raise ValueError("ambiguous TRAIN approach")
    start, end = max(runs, key=lambda pair: pair[1] - pair[0])
    result = [WAIT] * len(actions)
    result[start] = actions[end]
    return result


class Frames:
    """Only the current door columns are directional.

    Why this: the side of the opening just crossed predicts the label on a
    single training fold. Pool the flanks to prevent that shortcut. The
    previous local scene can inform timing but carries no remote door bits.
    """

    def __init__(self) -> None:
        self.previous: Bits = (0.0,) * 15

    def __call__(self, obs: Observation) -> tuple[Bits, Bits]:
        left, right = gate_pixels(obs)
        pooled = tuple((a + b) * 0.5 for a, b in zip(left, right, strict=True))
        keys = pooled[14:18]
        local = pooled[21:31] + pooled[36:41]
        context = keys + local + self.previous
        self.previous = local
        return left[:14] + context, right[:14] + context


def cycle_keys(x: Any, shift: int) -> Any:
    """Rotate the three reflected key distances while preserving the carried key and scene."""
    torch = require_torch()
    shifted = x[..., 14:17].roll(shift, dims=-1)
    return torch.cat((x[..., :14], shifted, x[..., 17:]), dim=-1)


class GateView:
    """A fresh, one-write memory port per episode. Only the control has a shutter."""

    def __init__(
        self, network: Any, *, fixed: bool, early: bool = False, frames: Frames | None = None
    ) -> None:
        self.network = network
        self.frames = Frames() if frames is None else frames
        self.shutter = LateView() if fixed else None
        self.early = early
        self.spent = False

    def __call__(self, obs: Observation) -> Observation:
        if self.spent:
            return (0.0, 0.0, *obs)
        torch = require_torch()
        with torch.no_grad():
            x = torch.tensor(self.frames(obs), dtype=torch.float32, device="cpu")
            left, right = self.network(x).flatten().tolist()
        if self.shutter is not None:
            # The fixed control gets timing only. Never use its side label.
            acquire = any(split_late(self.shutter(obs), 0)[1])
        elif self.early:
            acquire = left != right
        else:
            # Zero is the reference logit for WAIT in the three-way softmax.
            acquire = max(left, right) > 0
        self.spent = acquire
        return (float(acquire and left >= right), float(acquire and right > left), *obs)


def split_gate(obs: Observation, initial: int) -> tuple[Observation, Bits, int]:
    """Block a parallel side channel into the old navigation policy on every step."""
    center, _, context = split_late(obs[2:], initial)
    return center, obs[:2], context


class GatedRecall(LateRecall):
    fixed = False
    cycle_training_keys = False
    split = staticmethod(split_gate)
    frame_type: type[Frames] = Frames

    def __init__(self, reference: ExitRecall, *, seed: int) -> None:
        super().__init__(reference, seed=seed)
        torch = require_torch()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.gate = torch.nn.Sequential(
                torch.nn.Linear(INPUTS, HIDDEN, device="cpu", dtype=torch.float32),
                torch.nn.Tanh(),
                torch.nn.Linear(HIDDEN, 1, bias=False, device="cpu", dtype=torch.float32),
            )
        self.gate_updates = self.gate_attempted = 0

    def gate_digest(self) -> str:
        h = sha256()
        for p in self.gate.parameters():
            h.update(p.detach().contiguous().numpy().tobytes())
        return h.hexdigest()

    def digest(self) -> str:
        return sha256((super().digest() + self.gate_digest()).encode("ascii")).hexdigest()

    @staticmethod
    def intervention(preview: Bits, mode: str) -> Bits:
        # The early intervention changes only the acquisition decision.
        return preview if mode == "early" else LateRecall.intervention(preview, mode)

    def training_sensor(self) -> GateView:
        return GateView(self.gate, fixed=self.fixed, frames=self.frame_type())

    @staticmethod
    def training_batches(x: Any, y: Any) -> tuple[tuple[Any, Any], ...]:
        return ((x, y),)

    @staticmethod
    def gate_loss(logits: Any, labels: Any) -> Any:
        return require_torch().nn.functional.cross_entropy(logits, labels)

    def fit_bends(self, demos: tuple[Episode, ...], guard: Callable[[], None]) -> dict[str, float]:
        if (
            self.gate_attempted
            or not 1 <= len(demos) <= 16
            or any(len(trace) != 15 or not 0 < sum(r for _, _, r in trace) <= 1 for trace in demos)
        ):
            raise ValueError("expected one short TRAIN gate fit")
        torch = require_torch()
        features: list[tuple[Bits, Bits]] = []
        labels: list[int] = []
        for trace in demos:
            guard()
            frames = self.frame_type()
            labels.extend(targets(trace))
            features.extend(frames(obs) for obs, _, _ in trace)
        x = torch.tensor(features, device="cpu", dtype=torch.float32)
        y = torch.tensor(labels, device="cpu")
        batches = self.training_batches(x, y)
        optimizer = torch.optim.Adam(self.gate.parameters(), lr=0.04)
        for update in range(GATE_UPDATES):
            guard()
            optimizer.zero_grad(set_to_none=True)
            # Start from the original batch each time so every key distance
            # gets equal exposure without adding demonstrations or updates.
            batch, labels_for_update = batches[update % len(batches)]
            if self.cycle_training_keys:
                batch = cycle_keys(batch, update % 3)
            sides = self.gate(batch).squeeze(-1)
            logits = torch.cat((sides, torch.zeros_like(sides[:, :1])), dim=1)
            loss = self.gate_loss(logits, labels_for_update)
            loss.backward()
            if not torch.isfinite(loss) or any(
                not torch.isfinite(p.grad).all() for p in self.gate.parameters()
            ):
                raise ValueError("nonfinite gate fit")
            self.gate_attempted += 1
            optimizer.step()
            self.gate_updates += 1
            if any(not torch.isfinite(p).all() for p in self.gate.parameters()):
                raise ValueError("nonfinite gate parameters")
        result = super().fit_bends(demos, guard)
        result.update(
            gate_updates=self.gate_updates,
            gate_examples=len(labels),
            gate_loss=loss.item(),
            parameters=sum(p.numel() for p in (*self.extra, *self.gate.parameters())),
        )
        return result


class CycledRecall(GatedRecall):
    """Break the key-distance shortcut during fitting. Read ordinary frames at inference."""

    cycle_training_keys = True


class FixedRecall(GatedRecall):
    """Identical scorer, training and recurrent capacity with #660 acquisition timing."""

    fixed = True
