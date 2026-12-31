"""Learn to navigate before a door is visible and retain its later public glimpse."""

from collections.abc import Callable
from typing import Any

from src.adapters.minigrid_exit_memory import Bits
from src.adapters.minigrid_exit_reflection import reflect_context
from src.adapters.minigrid_exit_switchback import RouteRecall
from src.adapters.minigrid_late_view import LateView, split_late
from src.adapters.minigrid_return_gru import Observation
from src.shared.torch_runtime import require_torch


class LateRecall(RouteRecall):
    """Learn a navigation offset and two visual writes from TRAIN actions alone.

    An identity recurrent connection holds the learned write after the shutter
    closes. Read in a separate context if the view is transverse to the glimpse.
    Local floor and front pixels select the remaining readout dimensions.
    """

    channels = 2
    write_inputs = 3
    contexts = 32
    split = staticmethod(split_late)

    def training_sensor(self) -> Callable[[Observation], Observation]:
        return LateView()

    @staticmethod
    def intervention(preview: Bits, mode: str) -> Bits:
        left, right = preview
        if mode == "swapped":
            return right, left
        if mode == "pooled":
            mean = (left + right) * 0.5
            return mean, mean
        if mode not in ("intact", "forget", "reset"):
            raise ValueError("unknown late intervention")
        return preview

    @staticmethod
    def _prior(memory: Any, mode: str) -> Any:
        if mode == "forget" and memory is not None:
            ready, source, stored = memory
            return ready, source, stored.new_zeros(stored.shape)
        return None if mode == "reset" else memory

    def _residual(self, previews: Any, contexts: Any, prior: Any = None) -> tuple[Any, Any]:
        torch = require_torch()
        heading = (contexts // 16) % 4
        axis = 1 + heading % 2
        # Until pickup and realignment the cue policy gets exactly zero correction.
        ready = ((contexts >= 64) & (heading == 0)).long().cumsum(1)
        source = (axis * previews.any(-1)).cumsum(1)
        both = torch.cat((previews, previews.flip(-1)))
        stored = torch.nn.functional.linear(both, self.write.weight[:, :2]).tanh().cumsum(1)
        if prior is not None:
            ready = ready + prior[0]
            source = source + prior[1]
            stored = stored + prior[2]
        ready = ready.clamp_max(1)
        offset = self.write.weight[:, 2].tanh()
        features = (stored + offset) * ready.repeat(2, 1).unsqueeze(-1)
        transverse = (source != 0) & (source != axis)
        local = torch.cat((contexts, reflect_context(contexts))) % 16
        indices = local + 16 * transverse.repeat(2, 1)
        scores = torch.einsum("bth,btha->bta", features, self.read[indices])
        direct, mirror = scores.chunk(2)
        result = (direct + mirror[..., [1, 0, 2, 3, 4, 5, 6]]) * 0.5
        return result, (ready[:, -1:], source[:, -1:], stored[:, -1:])
