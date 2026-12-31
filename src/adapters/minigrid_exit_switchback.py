"""A wider key-row glimpse for the shared one- and two-corner policy."""

import numpy as np

from src.adapters.minigrid_exit_bend import BendRecall, bend_view, intervene, split_view
from src.adapters.minigrid_exit_memory import Bits
from src.adapters.minigrid_exit_recall import ExitRecall
from src.adapters.minigrid_exit_sensor import _pixel
from src.adapters.minigrid_return_gru import Observation
from src.core.minigrid_key_door import _public_image


def switch_view(obs: Observation) -> Observation:
    """The choice is beside the door. Reveal it at contact only once facing it."""
    sensed = bend_view(obs)
    image = _public_image(sensed)
    result = list(sensed)
    for x in (2, 4):
        if image[x, 6, 0] == 4 and image[x, 6, 2] != 0:
            walls = np.argwhere(image[:, :, 0] == 2)
            if not len(walls):
                raise ValueError("missing wall for side contact")
            a, b = walls[np.argmin(np.abs(walls - (3, 6)).sum(axis=1))]
            result[_pixel(x, 6)] = sensed[_pixel(int(a), int(b))]
    return tuple(result)


def split_route(obs: Observation, initial: int) -> tuple[Observation, Bits, int]:
    """Keep near evidence unchanged. Resolve doors beyond the first wall relative to visible floor."""
    image = _public_image(obs)
    center = list(obs)
    beyond = [0.0] * 4
    if image[2, 6, 0] == image[4, 6, 0] == 5:
        walls = np.flatnonzero(image[3, :6, 0] == 2)
        if len(walls):
            plane = int(walls[-1])
            # Describe door pixels relative to the floor beside the end wall.
            # A centered door alone cannot distinguish mirrored passages.
            for side, lane in enumerate((2, 4)):
                if image[lane, plane + 1, 0] != 1:
                    continue
                for offset, x in enumerate((2 * lane - 3, 3)):
                    for y in range(plane):
                        if image[x, y, 0] == 4 and image[x, y, 2] != 0:
                            beyond[2 * side + offset] = 1.0
                            center[_pixel(x, y)] = obs[_pixel(3, plane)]
    view, near, context = split_view(tuple(center), initial)
    return view, near + tuple(beyond), context


def manipulate(preview: Bits, mode: str) -> Bits:
    return intervene(preview[:4], mode) + intervene(preview[4:], mode)


class RouteRecall(BendRecall):
    """One shared contextual readout, with four additional visual input channels."""

    channels = 8
    demo_limit = 32
    split = staticmethod(split_route)
    intervention = staticmethod(manipulate)

    def __init__(self, reference: ExitRecall, *, seed: int) -> None:
        super().__init__(reference.vision, seed=seed)
        # Both readouts start from exactly the same frozen visual and action policy.
        self.gru.load_state_dict(reference.gru.state_dict())
        self.head.load_state_dict(reference.head.state_dict())
