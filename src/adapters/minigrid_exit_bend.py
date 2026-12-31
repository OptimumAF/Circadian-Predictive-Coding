"""Learn action corrections from a peripheral glimpse and subsequent egocentric views."""

from collections.abc import Callable
from hashlib import sha256
from typing import Any

import numpy as np

from src.adapters.minigrid_exit_memory import Bits
from src.adapters.minigrid_exit_recall import ExitRecall
from src.adapters.minigrid_exit_sensor import _pixel
from src.adapters.minigrid_exit_shutter import _heading
from src.adapters.minigrid_exit_vision import ExitVision
from src.adapters.minigrid_return_gru import Episode, Observation
from src.core.minigrid_key_door import _public_image
from src.shared.torch_runtime import require_torch

WIDTH = 16
UPDATES = 192
MODES = ("intact", "pooled", "swapped", "reset")


def bend_view(obs: Observation) -> Observation:
    """Expose remote closed doors only while alongside both keys. Keep contact pixels."""
    image = _public_image(obs)
    if image[2, 6, 0] == image[4, 6, 0] == 5:
        return obs
    result = list(obs)
    for x, y in np.argwhere((image[:, :, 0] == 4) & (image[:, :, 2] != 0)):
        if abs(x - 3) + 6 - y <= 1:
            continue
        # Sample a nearby wall rather than the padding outside the grid.
        walls = np.argwhere(image[:, :, 0] == 2)
        if not len(walls):
            raise ValueError("no wall to hide remote door")
        a, b = walls[np.argmin(np.abs(walls - (3, 6)).sum(axis=1))]
        result[_pixel(int(x), int(y))] = obs[_pixel(int(a), int(b))]
    return tuple(result)


def split_view(obs: Observation, initial: int) -> tuple[Observation, Bits, int]:
    """Separate peripheral evidence from the original policy's central door channels."""
    image = _public_image(obs)
    front = image[3, 5, 0]
    category = 1 if front == 2 else 2 if front == 5 else 3 if front == 4 else 0
    sides = int(image[2, 6, 0] == 1) + 2 * int(image[4, 6, 0] == 1)
    heading = (_heading(obs[-1]) - initial) % 4
    context = category + 4 * sides + 16 * heading
    preview = [0.0] * 4
    center = list(obs)
    if image[2, 6, 0] == image[4, 6, 0] == 5:
        # Compare depths to the visible end of the stem. No absolute map coordinates.
        walls = np.flatnonzero(image[3, :6, 0] == 2)
        if len(walls):
            plane = int(walls[-1])
            for side, x in enumerate((0, 6)):
                for y in range(6):
                    if image[x, y, 0] == 4 and image[x, y, 2] != 0:
                        preview[2 * side + int(y > plane)] = 1.0
                        center[_pixel(x, y)] = obs[_pixel(3, plane)]
    return tuple(center), tuple(preview), context


def intervene(preview: Bits, mode: str) -> Bits:
    if mode == "pooled":
        left, right = sum(preview[:2]) / 2, sum(preview[2:]) / 2
        return left, left, right, right
    if mode == "swapped":
        return preview[1], preview[0], preview[3], preview[2]
    if mode not in ("intact", "reset"):
        raise ValueError("unknown bend intervention")
    return preview


class BendRecall(ExitRecall):
    """A learned write and contextual read with an identity recurrent connection.

    Why this: a zero input should maintain the stored observation across turns.
    No preview means zero correction in every context, including straight rooms.
    """

    channels = 4
    write_inputs: int | None = None
    contexts = 64
    demo_limit = 16
    split = staticmethod(split_view)
    intervention = staticmethod(intervene)

    def __init__(self, vision: ExitVision, *, seed: int) -> None:
        super().__init__(vision, seed=seed, anchored=True)
        torch = require_torch()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.write = torch.nn.Linear(
                self.write_inputs or self.channels,
                WIDTH,
                bias=False,
                device="cpu",
                dtype=torch.float32,
            )
        self.read = torch.nn.Parameter(
            torch.zeros((self.contexts, WIDTH, 7), device="cpu", dtype=torch.float32)
        )
        self.extra = [self.write.weight, self.read]
        self.bend_updates = self.bend_attempted = 0

    def digest(self) -> str:
        h = sha256(super().digest().encode("ascii"))
        for p in self.extra:
            h.update(p.detach().contiguous().numpy().tobytes())
        return h.hexdigest()

    def _residual(self, previews: Any, contexts: Any, prior: Any = None) -> tuple[Any, Any]:
        torch = require_torch()
        memory = self.write(previews).tanh().cumsum(dim=1)
        if prior is not None:
            memory = memory + prior
        scores = torch.einsum("bth,btha->bta", memory, self.read[contexts])
        return scores, memory[:, -1:]

    def training_sensor(self) -> Callable[[Observation], Observation]:
        return bend_view

    @staticmethod
    def _prior(memory: Any, mode: str) -> Any:
        return None if mode == "reset" else memory

    def fit_bends(self, demos: tuple[Episode, ...], guard: Callable[[], None]) -> dict[str, float]:
        """Train on equal length routes. Only scores below a unit action margin need repair."""
        if (
            self.bend_attempted
            or not 1 <= len(demos) <= self.demo_limit
            or not 1 <= len(demos[0]) <= 16
        ):
            raise ValueError("expected one bounded bend fit")
        torch = require_torch()
        frames, contexts, actions, frozen = [], [], [], []
        for trace in demos:
            if len(trace) != len(demos[0]) or not 0 < sum(r for _, _, r in trace) <= 1:
                raise ValueError("expected equal length successful demonstrations")
            state = None
            initial = _heading(trace[0][0][-1])
            sensor = self.training_sensor()
            for obs, action, _ in trace:
                guard()
                if type(action) is not int or not 0 <= action < 7:
                    raise ValueError("expected native action")
                central, preview, context = self.split(sensor(obs), initial)
                scores, state, _, _ = self.scores(central, state, indexed=True)
                frames.append(preview)
                contexts.append(context)
                actions.append(action)
                frozen.append(scores)
        x = torch.tensor(frames, dtype=torch.float32, device="cpu").view(
            len(demos), -1, self.channels
        )
        indices = torch.tensor(contexts, device="cpu").view(len(demos), -1)
        targets = torch.tensor(actions, device="cpu")[:, None]
        baseline = torch.stack(frozen)
        optimizer = torch.optim.Adam(self.extra, lr=0.08)
        losses = []
        for _ in range(UPDATES):
            guard()
            optimizer.zero_grad(set_to_none=True)
            residual, _ = self._residual(x, indices)
            logits = baseline + residual.reshape(-1, 7)
            other = logits.scatter(1, targets, -torch.inf).amax(1, keepdim=True)
            loss = (1 + other - logits.gather(1, targets)).relu().square().mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite bend loss")
            losses.append(loss.item())
            loss.backward()
            if any(not torch.isfinite(p.grad).all() for p in self.extra):
                raise ValueError("nonfinite bend gradient")
            self.bend_attempted += 1
            optimizer.step()
            self.bend_updates += 1
            if any(not torch.isfinite(p).all() for p in self.extra):
                raise ValueError("nonfinite bend parameters")
        return dict(
            examples=len(actions),
            updates=self.bend_updates,
            loss_first=losses[0],
            loss_last=losses[-1],
        )

    def step(
        self,
        sensed: Observation,
        hidden: Any,
        *,
        reset: bool = False,
        indexed: bool = True,
        mode: str = "intact",
    ) -> tuple[int, Any, Bits, Bits]:
        if reset or not indexed:
            raise ValueError("the frozen policy requires indexed recall")
        torch = require_torch()
        state, memory, initial = (None, None, _heading(sensed[-1])) if hidden is None else hidden
        center, preview, context = self.split(sensed, initial)
        scores, state, frame, inputs = self.scores(center, state, indexed=True)
        with torch.no_grad():
            x = torch.tensor(
                [[self.intervention(preview, mode)]], dtype=torch.float32, device="cpu"
            )
            indices = torch.tensor([[context]], device="cpu")
            correction, memory = self._residual(x, indices, self._prior(memory, mode))
            logits = scores + correction[0, 0]
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite bend scores")
            return int(logits.argmax().item()), (state, memory, initial), frame, inputs
