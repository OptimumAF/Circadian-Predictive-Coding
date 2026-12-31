"""Keep passage side and door displacement separate in the public key-row glimpse."""

from typing import Any

from src.shared.torch_runtime import require_torch


def components(previews: Any) -> Any:
    """Project the eight camera channels to edge mass, beyond mass, side, dx and dy.

    Left and up are negative. Edge depth is relative to the end wall, and
    horizontal displacement beyond the wall is relative to the visible lane.
    Linear combinations also preserve pooled evidence and empty frames.
    """
    torch = require_torch()
    if not previews.ndim or previews.shape[-1] != 8:
        raise ValueError("expected eight public preview channels")
    far_l, near_l, far_r, near_r, outer_l, inner_l, outer_r, inner_r = previews.unbind(-1)
    edge = far_l + near_l + far_r + near_r
    beyond = outer_l + inner_l + outer_r + inner_r
    side = (far_r + near_r + outer_r + inner_r) - (far_l + near_l + outer_l + inner_l)
    dx = (inner_l + outer_r) - (outer_l + inner_r)
    dy = (near_l + near_r) - (far_l + far_r)
    return torch.stack((edge, beyond, side, dx, dy), dim=-1)


def rotate_xy(x: Any, y: Any, heading: Any) -> tuple[Any, Any]:
    """Express a right/down vector after clockwise quarter-turns from its initial view."""
    torch = require_torch()
    turns = torch.as_tensor(heading, device=x.device)
    odd = turns % 2 == 1
    right = torch.where(odd, y, x)
    down = torch.where(odd, -x, y)
    return torch.where(turns >= 2, -right, right), torch.where(turns >= 2, -down, down)
