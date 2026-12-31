"""Limit distant door glimpses using only public pixels and the initial heading."""

from math import isfinite

import numpy as np

from src.adapters.minigrid_exit_sensor import _pixel
from src.adapters.minigrid_return_gru import Observation
from src.core.minigrid_key_door import _public_image


def _heading(direction: float) -> int:
    if type(direction) is not float or not isfinite(direction) or not -1 <= direction <= 1:
        raise ValueError("expected a normalized public direction")
    raw = (direction + 1.0) * 1.5
    if abs(raw - round(raw)) > 1e-8:
        raise ValueError("expected an exact public direction")
    return round(raw)


def shutter(observation: Observation, initial_direction: float, distance: int) -> Observation:
    """Pass the original at 2, expose one aligned depth at 3..6, hide all previews at 7."""
    if type(distance) is not int or not 2 <= distance <= 7:
        raise ValueError("expected a native integer viewing distance in 2..7")
    image = _public_image(observation)
    turn = (_heading(observation[-1]) - _heading(initial_direction)) % 4
    if distance == 2:
        return observation
    sensed = list(observation)
    closed = (image[:, :, 0] == 4) & (image[:, :, 2] != 0)
    for col, row in np.argwhere(closed):
        x, y = int(col), int(row)
        # Project onto the original approach axis even during a turn toward a key.
        depth = (6 - y, 3 - x, y - 6, x - 3)[turn]
        if depth <= 1 or (turn == 0 and depth == distance):
            continue
        # Prefer the same wall plane so the replacement also matches its color.
        walls = np.argwhere(image[:, :, 0] == 2)
        if not len(walls):
            raise ValueError("expected a visible wall to cover the distant door")
        if turn == 0 and image[3, y, 0] == 2:
            a, b = 3, y
        else:
            plane = 1 - turn % 2
            same_plane = walls[walls[:, plane] == (x, y)[plane]]
            source = same_plane if len(same_plane) else walls
            a, b = source[np.argmin(np.abs(source - (x, y)).sum(axis=1))]
        sensed[_pixel(x, y)] = observation[_pixel(int(a), int(b))]
    return tuple(sensed)


def pooled_preview(observation: Observation) -> tuple[float, float]:
    """Read closed doors on either side of distant rows with a wall in the middle."""
    image = _public_image(observation)
    closed = (image[:, :5, 0] == 4) & (image[:, :5, 2] != 0)
    rows = image[3, :5, 0] == 2
    return float(closed[:3, rows].any()), float(closed[4:, rows].any())
