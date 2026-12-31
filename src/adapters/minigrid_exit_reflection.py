"""Horizontal reflection symmetry for the learned route correction only."""

from typing import Any

from src.adapters.minigrid_exit_switchback import RouteRecall
from src.shared.torch_runtime import require_torch


def reflect_context(context: Any) -> Any:
    """Mirror the public lateral floor bits and negate relative heading."""
    heading = (-(context // 16)) % 4
    return context % 4 + 8 * ((context // 4) % 2) + 4 * ((context // 8) % 2) + 16 * heading


class ReflectedRecall(RouteRecall):
    """Average two views of the same learned head, using shared weights.

    The second state is carried in the second half of the batch. Reflection
    swaps left and right, preserving depth and inner/outer position. No
    mirrored labels, turn targets or held-out demonstrations are supplied.
    """

    def _residual(self, previews: Any, contexts: Any, prior: Any = None) -> tuple[Any, Any]:
        torch = require_torch()
        reflected = previews[..., [2, 3, 0, 1, 6, 7, 4, 5]]
        both, memory = super()._residual(
            torch.cat((previews, reflected), dim=0),
            torch.cat((contexts, reflect_context(contexts)), dim=0),
            prior,
        )
        direct, flipped = both.chunk(2, dim=0)
        return (direct + flipped[..., [1, 0, 2, 3, 4, 5, 6]]) * 0.5, memory
