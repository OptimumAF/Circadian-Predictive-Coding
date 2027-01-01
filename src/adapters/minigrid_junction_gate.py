"""Let the learned gate see paths beside a lock, without routing on room identity."""

from typing import Any

from src.adapters.minigrid_exit_gate import Frames, WAIT
from src.adapters.minigrid_exit_memory import Bits
from src.adapters.minigrid_forward_gate import BalancedRecall
from src.adapters.minigrid_return_gru import Observation
from src.core.minigrid_key_door import _public_image


class JunctionFrames(Frames):
    """Pool visible floor at offsets two and three on and just beyond lock rows."""

    def __call__(self, obs: Observation) -> tuple[Bits, Bits]:
        left, right = super().__call__(obs)
        image = _public_image(obs)
        objects = image[:, :, 0]
        rows = ((objects == 4) & (image[:, :, 2] != 0)).any(axis=0).nonzero()[0]
        ahead = rows[rows > 0] - 1
        # Replace four outer contact coordinates. Keep all seven door columns
        # and near contacts. Both reflections see the same undirected context.
        floor = tuple(
            float((objects[[3 - i, 3 + i]][:, depth] == 1).any())
            for depth in (rows, ahead)
            for i in (2, 3)
        )

        def augment(bits: Bits) -> Bits:
            return bits[:7] + floor[:2] + bits[9:12] + floor[2:] + bits[14:]

        return augment(left), augment(right)


class JunctionRecall(BalancedRecall):
    """Contrast each TRAIN write with lock views beside a continuing passage."""

    frame_type = JunctionFrames

    @staticmethod
    def training_batches(x: Any, y: Any) -> tuple[tuple[Any, Any], ...]:
        batches = BalancedRecall.training_batches(x, y)
        for features, labels in batches:
            writes = (labels != WAIT).nonzero().flatten()
            # These three tail slots follow the demonstrated exit choice. The
            # route learner still receives the original unmodified trajectories.
            for offset, columns in enumerate(((7, 8), (12, 13), (7, 8, 12, 13))):
                slots = writes - writes % 15 + 12 + offset
                features[slots] = features[writes]
                for column in columns:
                    features[slots, :, column] = 1
        return batches
