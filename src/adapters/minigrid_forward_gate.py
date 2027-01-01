"""TRAIN-only visibility changes for the existing one-write gate."""

from typing import Any

from src.adapters.minigrid_exit_gate import CycledRecall, WAIT
from src.shared.torch_runtime import require_torch


class ForwardRecall(CycledRecall):
    """Vary the scene where the exit first appears. Online inference is unchanged."""

    @staticmethod
    def training_batches(x: Any, y: Any) -> tuple[tuple[Any, Any], ...]:
        """Reuse two approach slots per short demonstration without adding updates.

        At inference the second slot is unreachable if the gate already wrote.
        Training it to wait even when the door is visible penalizes acquisition
        during forward travel. Pair each positive with its door-free counterpart
        instead. The four variants cross evenly with the three key positions.
        """
        starts = (y != WAIT).nonzero().flatten()
        if len(starts) * 15 != len(y) or any(
            i - 15 * j not in (7, 9) for j, i in enumerate(starts.tolist())
        ):
            raise ValueError("expected one annotated approach per short TRAIN trace")
        variants = []
        for variant in range(4):
            features, labels = x.clone(), y.clone()
            # Alternate turn views with views one or more moves into a straight.
            visible = starts + variant % 2
            hidden = starts + 1 - variant % 2
            if variant == 3:
                # Repeat the previous local corridor scene. Remote door bits
                # are never part of the gate's previous-frame context.
                features[visible, :, 33:] = x[visible, :, 18:33]
            features[hidden] = features[visible]
            features[hidden, :, :14] = 0
            labels[visible] = y[starts]
            labels[hidden] = WAIT
            if variant >= 2:
                # The same distant side cue can appear at the keys or on the
                # first step away. Preserve those scenes and their wait labels.
                before = starts - starts % 15 + (4 if variant == 2 else 5)
                features[before, :, :14] = x[starts, :, :14]
            variants.append((features, labels))
        return tuple(variants)


class DistractorRecall(ForwardRecall):
    """Teach the same gate to wait when a side is visible on the way to the keys."""

    @staticmethod
    def training_batches(x: Any, y: Any) -> tuple[tuple[Any, Any], ...]:
        batches = ForwardRecall.training_batches(x, y)
        starts = (y != WAIT).nonzero().flatten()
        cue = starts - starts % 15
        # The first two slots are WAIT at the cue and the key branch. Reuse
        # each demonstration's own door columns, varying the preceding scene
        # without giving the gate a timestep or a pickup flag.
        for variant, (features, _) in enumerate(batches):
            if variant == 0:
                continue
            features[cue, :, :14] = x[starts, :, :14]
            features[cue + 1, :, :14] = x[starts, :, :14]
            if variant >= 2:
                # Borrow just the flanks of the outgoing corridor. Keep the
                # original empty center and the visible keys before pickup.
                features[cue, :, 18:23] = x[cue + 5, :, 18:23]
                previous = x[cue, :, 18:33] if variant == 2 else features[cue, :, 18:33]
                features[cue, :, 33:] = previous
                features[cue + 1, :, 33:] = features[cue, :, 18:33]
        return batches


class BalancedRecall(DistractorRecall):
    """Give the single acquisition and all waits equal total weight per demonstration."""

    @staticmethod
    def gate_loss(logits: Any, labels: Any) -> Any:
        # targets() provides one write and fourteen waits per 15-action trace.
        weights = logits.new_tensor((14.0, 14.0, 1.0))
        return require_torch().nn.functional.cross_entropy(logits, labels, weight=weights)
