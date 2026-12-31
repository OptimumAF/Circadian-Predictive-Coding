"""Encode both reflections of a public frame for shared left/right gate scores."""

import numpy as np

from src.adapters.minigrid_exit_memory import Bits
from src.adapters.minigrid_return_gru import Observation
from src.core.minigrid_key_door import _public_image

_LOCAL = ((2, 6), (3, 6), (4, 6), (3, 5))
_OBJECTS = (1, 2, 5, 4)  # Empty, wall, key, door. Other objects share the fifth slot.
WIDTH = 3 * 7 + len(_LOCAL) * (len(_OBJECTS) + 1)


def gate_pixels(obs: Observation) -> tuple[Bits, Bits]:
    """Use all rows for occupancy and preserve same-row contact as a separate feature."""
    image = _public_image(obs)
    objects = image[:, :, 0]
    closed = (objects == 4) & (image[:, :, 2] != 0)
    doors = closed.any(axis=1)
    keys = (objects == 5).any(axis=1)

    def features(order: slice) -> Bits:
        local = objects[order]
        values = np.concatenate((doors[order], closed[order, 6], keys[order]))
        bits = [float(value) for value in values]
        for cell in _LOCAL:
            obj = local[cell]
            bits.extend(float(obj == kind) for kind in _OBJECTS)
            bits.append(float(obj not in _OBJECTS))
        return tuple(bits)

    return features(slice(None)), features(slice(None, None, -1))
