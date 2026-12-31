"""Perturb public exit pixels and read a preview from a single sensed frame.

The caller owns the simulator and any history carried across decisions.
"""

import numpy as np

from src.adapters.minigrid_return_gru import Observation
from src.core.minigrid_key_door import _public_image


def _pixel(x: int, y: int) -> slice:
    # Copy the original normalized triples verbatim to preserve exact pixel equality.
    start = (7 * x + y) * 3
    return slice(start, start + 3)


def sense_exit(observation: Observation, mode: str) -> Observation:
    """Hide or mirror side doors only on rows where a wall faces the agent."""
    if mode not in ("clear", "obscured", "ambiguous", "no_preview"):
        raise ValueError("unknown exit sensor mode")
    image = _public_image(observation)
    if mode == "clear":
        return observation
    sensed = list(observation)
    for y in (5, 4) if mode == "no_preview" else (5,):
        if image[3, y, 0] != 2:
            continue
        doors = np.flatnonzero((image[:, y, 0] == 4) & (image[:, y, 2] != 0))
        if mode == "ambiguous":
            if len(doors) == 1:
                source = int(doors[0])
                mirror = 6 - source
                if image[mirror, y, 0] == 2:
                    sensed[_pixel(mirror, y)] = observation[_pixel(source, y)]
        else:
            for x in doors:
                sensed[_pixel(int(x), y)] = observation[_pixel(3, y)]
    return tuple(sensed)


def preview_features(observation: Observation) -> tuple[float, float]:
    """Pool left and right closed-door bearings two cells ahead after sensing."""
    image = _public_image(observation)
    closed = (image[:, 4, 0] == 4) & (image[:, 4, 2] != 0)
    return float(closed[:3].any()), float(closed[4:].any())
