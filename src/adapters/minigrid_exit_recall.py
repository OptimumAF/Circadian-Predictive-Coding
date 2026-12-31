"""Recurrent repair of public exit pixels over variable native action delays."""

from collections.abc import Callable
from hashlib import sha256
from typing import Any

from src.adapters.minigrid_exit_memory import Bits, EMPTY
from src.adapters.minigrid_exit_sensor import sense_exit
from src.adapters.minigrid_exit_shutter import _heading, pooled_preview, shutter
from src.adapters.minigrid_exit_vision import EXTRA, ExitVision, exit_features
from src.adapters.minigrid_return_gru import Episode, Observation
from src.shared.torch_runtime import require_torch

UPDATES = 192
MODES = ("obscured", "ambiguous")
TRAIN_VIEWS = (("clear", 2), *((m, d) for d in (2, 3, 4) for m in MODES))
WIDTH = 8
Sequence = tuple[tuple[Bits, Bits, Bits], ...]


def sequences(episodes: tuple[Episode, ...], guard: Callable[[], None]) -> tuple[Sequence, ...]:
    """Pair corrupted TRAIN inputs with the same shutter before end-wall corruption."""
    if not 1 <= len(episodes) <= 24:
        raise ValueError("expected bounded demonstrations")
    examples = []
    for trace in episodes:
        if not 1 <= len(trace) <= 16 or not 0 < sum(r for _, _, r in trace) <= 1:
            raise ValueError("expected a successful demonstration")
        for mode, distance in TRAIN_VIEWS:
            guard()
            previous = EMPTY
            rows = []
            for obs, _, _ in trace:
                view = shutter(obs, trace[0][0][-1], distance)
                sensed = sense_exit(view, mode)
                current = exit_features(sensed, rich=True)[-EXTRA:]
                target = exit_features(view, rich=True)[-2:]
                rows.append((current, previous, target))
                previous = pooled_preview(sensed)
            examples.append(tuple(rows))
    return tuple(examples)


def _batch(
    torch: Any, examples: tuple[Sequence, ...], *, augmented: bool = False
) -> tuple[Any, Any]:
    """Independent right-padded rows. No padding contributes to the loss."""
    limit = 32 if augmented else 24
    if not 1 <= len(examples) <= limit * len(TRAIN_VIEWS) or any(
        not 1 <= len(seq) <= 16 for seq in examples
    ):
        raise ValueError("expected bounded visual sequences")
    length = max(map(len, examples))
    data = torch.zeros((len(examples), length, EXTRA + 4), dtype=torch.float32, device="cpu")
    mask = torch.zeros((len(examples), length), dtype=torch.bool, device="cpu")
    for i, seq in enumerate(examples):
        data[i, : len(seq)] = torch.tensor(
            [x + previous + target for x, previous, target in seq],
            dtype=torch.float32,
            device="cpu",
        )
        mask[i, : len(seq)] = True
    return data, mask


class ExitRecall:
    """A GRU remembers previews. The frozen action policy keeps its own separate state."""

    def __init__(self, vision: ExitVision, *, seed: int, anchored: bool = False) -> None:
        if not vision.rich or type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("expected rich policy and nonnegative 63-bit seed")
        if type(anchored) is not bool:
            raise ValueError("expected a boolean correction mode")
        self.anchored = anchored
        self.vision = vision
        torch = require_torch()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            # Without biases the empty preview stream keeps the initial zero state.
            self.gru = torch.nn.GRU(
                2, WIDTH, batch_first=True, bias=False, device="cpu", dtype=torch.float32
            )
            self.head = torch.nn.Sequential(
                torch.nn.Linear(EXTRA + WIDTH, 32, device="cpu", dtype=torch.float32),
                torch.nn.ReLU(),
                torch.nn.Linear(32, 2, device="cpu", dtype=torch.float32),
            )
        self.parameters = [*self.gru.parameters(), *self.head.parameters()]
        self.updates = self.updates_attempted = 0

    def digest(self) -> str:
        h = sha256(self.vision.digest().encode("ascii"))
        for p in self.parameters:
            h.update(p.detach().contiguous().numpy().tobytes())
        return h.hexdigest()

    def _forward(self, inputs: Any, state: Any = None) -> tuple[Any, Any]:
        torch = require_torch()
        current = inputs[..., :EXTRA]
        memory, state = self.gru(inputs[..., EXTRA:], state)
        # A visual skip favors copying unambiguous pixels. Learned logits can
        # overturn either bit on any frame, without a turn or mode gate.
        logits = self.head(torch.cat((current, memory), dim=-1))
        if self.anchored:
            # Subtract the same readout at empty memory. The bias-free GRU
            # stays at zero without previews, so no new bit can appear from
            # the wall and adjacent-door channels alone.
            empty = torch.cat((current, torch.zeros_like(memory)), dim=-1)
            logits = logits - self.head(empty)
        return logits + 3.0 * (2.0 * current[..., -2:] - 1.0), state

    def fit(
        self, examples: tuple[Sequence, ...], guard: Callable[[], None], *, augmented: bool = False
    ) -> dict[str, float]:
        if self.updates_attempted:
            raise ValueError("expected one fit")
        torch = require_torch()
        data, mask = _batch(torch, examples, augmented=augmented)
        targets = data[..., -2:][mask]
        optimizer = torch.optim.Adam(self.parameters, lr=0.03)
        losses = []
        for _ in range(UPDATES):
            guard()
            optimizer.zero_grad(set_to_none=True)
            logits, _ = self._forward(data[..., :-2])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[mask], targets)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite visual sequence loss")
            losses.append(loss.item())
            loss.backward()
            if any(not torch.isfinite(p.grad).all() for p in self.parameters):
                raise ValueError("nonfinite visual sequence gradient")
            self.updates_attempted += 1
            optimizer.step()
            self.updates += 1
            if any(not torch.isfinite(p).all() for p in self.parameters):
                raise ValueError("nonfinite visual sequence parameters")
        return dict(
            examples=len(targets), updates=self.updates, loss_first=losses[0], loss_last=losses[-1]
        )

    def step(
        self, sensed: Observation, hidden: Any, *, reset: bool = False, indexed: bool = False
    ) -> tuple[int, Any, Bits, Bits]:
        scores, state, frame, inputs = self.scores(sensed, hidden, reset=reset, indexed=indexed)
        return int(scores.argmax().item()), state, frame, inputs

    def scores(
        self, sensed: Observation, hidden: Any, *, reset: bool = False, indexed: bool = False
    ) -> tuple[Any, Any, Bits, Bits]:
        """Reset ablation discards only the visual GRU, preserving the last glimpse."""
        torch = require_torch()
        policy_state, visual_state, previous = (None, None, EMPTY) if hidden is None else hidden
        frame = exit_features(sensed, rich=True)
        inputs = frame[-EXTRA:] + previous
        with torch.no_grad():
            x = torch.tensor([[inputs]], dtype=torch.float32, device="cpu")
            if indexed:
                if reset:
                    raise ValueError("select one visual intervention")
                heading = _heading(sensed[-1])
                logits, state = self._indexed(x, visual_state, heading)
            else:
                logits, state = self._forward(x, None if reset else visual_state)
            if not torch.isfinite(logits).all() or not torch.isfinite(state).all():
                raise ValueError("nonfinite visual inference")
            repaired = frame[:-2] + tuple(float(b) for b in (logits[0, 0] >= 0).tolist())
        scores, policy_state = self.vision.score_features(repaired, policy_state)
        if indexed:
            state = (state, heading)
        return scores, (policy_state, state, pooled_preview(sensed)), repaired, inputs

    def _indexed(self, x: Any, visual_state: Any, heading: int) -> tuple[Any, Any]:
        """Advance four independent views with shared weights and read only the current one."""
        bank, source = (None, heading) if visual_state is None else visual_state
        # A turn lies between the preview and this prediction. Write the
        # preview to its own view, even when the current heading has changed.
        batch = x.new_zeros((4, 1, EXTRA + 2))
        batch[source, :, EXTRA:] = x[0, :, EXTRA:]
        batch[heading, :, :EXTRA] = x[0, :, :EXTRA]
        logits, bank = self._forward(batch, bank)
        return logits[heading : heading + 1], bank
