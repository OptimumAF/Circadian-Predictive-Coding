"""Separate the visible passage from the door offset in remembered camera evidence."""

from typing import Any

from src.adapters.minigrid_exit_coordinates import components, rotate_xy
from src.adapters.minigrid_exit_reflection import reflect_context
from src.adapters.minigrid_exit_switchback import RouteRecall
from src.shared.torch_runtime import require_torch


class FactorRecall(RouteRecall):
    """Ablation with #648's heading-indexed readout and a five-input write."""

    write_inputs = 5

    def _residual(self, previews: Any, contexts: Any, prior: Any = None) -> tuple[Any, Any]:
        torch = require_torch()
        factors = components(previews)
        mirrored = factors * factors.new_tensor([1, 1, -1, -1, 1])
        both, memory = super()._residual(
            torch.cat((factors, mirrored)), torch.cat((contexts, reflect_context(contexts))), prior
        )
        direct, flipped = both.chunk(2)
        return (direct + flipped[..., [1, 0, 2, 3, 4, 5, 6]]) * 0.5, memory


class LocalRecall(RouteRecall):
    """Store signed factors before the learned projection. Share weights across headings.

    An asymmetric pair of floor pixels describes a visible passage. Use its
    agreement with the remembered side there. At equal flanks use the door
    displacement instead. This is a fixed feature selection prior. All seven
    score corrections and the projection are learned from TRAIN actions.
    """

    write_inputs = 5
    contexts = 16
    align = False

    def _features(self, memory: Any, contexts: Any) -> Any:
        torch = require_torch()
        edge, beyond, side, x, y = memory.unbind(-1)
        if self.align:
            x, y = rotate_xy(x, y, contexts // 16)
        contrast = (contexts // 8) % 2 - (contexts // 4) % 2
        equal = contrast == 0
        return torch.stack((edge, beyond, side * contrast, x * equal, y * equal), dim=-1)

    def _residual(self, previews: Any, contexts: Any, prior: Any = None) -> tuple[Any, Any]:
        torch = require_torch()
        memory = components(previews).cumsum(dim=1)
        if prior is not None:
            memory = memory + prior
        local = self._features(memory, contexts)
        # Under reflection the two sides exchange together, so their agreement
        # is unchanged. Only the horizontal displacement changes sign.
        mirrored = local * local.new_tensor([1, 1, 1, -1, 1])
        indices = torch.cat((contexts, reflect_context(contexts))) % 16
        representation = self.write(torch.cat((local, mirrored))).tanh()
        direct, flipped = torch.einsum("bth,btha->bta", representation, self.read[indices]).chunk(2)
        scores = (direct + flipped[..., [1, 0, 2, 3, 4, 5, 6]]) * 0.5
        return scores, memory[:, -1:]


class AlignedRecall(LocalRecall):
    """Express the stored offset in the agent's current view before reading it."""

    align = True
