"""Register a visible corridor endpoint in the original seven-column key-row camera."""

import numpy as np


def register_glimpse(near: np.ndarray, field: np.ndarray) -> np.ndarray:
    """Translate public pixels only. Keep the agent, keys and local view in place.

    MiniGrid coordinates are (column, row, channel), with the agent at the bottom.
    Use only the closest seven rows even when extra columns are available. If the
    far end of the crossing is clipped, do not infer the unseen exit from absence.
    """
    if (
        near.shape != (7, 7, 3)
        or field.shape not in ((7, 7, 3), (13, 13, 3))
        or near.dtype != np.uint8
        or field.dtype != np.uint8
    ):
        raise ValueError("expected native seven- or thirteen-column camera")
    if not near[2, 6, 0] == near[4, 6, 0] == 5:
        return near
    band = field[:, -7:]
    mid = len(band) // 2
    walls = np.flatnonzero(band[mid, :6, 0] == 2)
    if not len(walls):
        return near
    plane = int(walls[-1])
    sides = [s for s in (-1, 1) if band[mid + s, plane + 1, 0] == 1]
    if len(sides) != 1 or plane + 2 >= 6:
        return near
    side = sides[0]
    lane = mid + side
    while 0 <= lane + side < len(band) and band[lane + side, plane + 1, 0] == 1:
        lane += side
    if lane in (0, len(band) - 1) or band[lane, plane, 0] != 1:
        return near

    image = near.copy()
    if band[lane, plane + 2, 0] == 1:
        # A fork spans both sides of the crossing. Register the fork at
        # offset two, moving BOTH possible door pixels with their surroundings.
        for offset in (-1, 0, 1):
            image[3 + (2 + offset) * side, plane : plane + 3] = band[
                lane + offset * side, plane : plane + 3
            ]
    else:
        # The passage continues away from the camera. Center its distant
        # strip one column off axis, padding missing peripheral pixels as unseen.
        image[:, :plane] = 0
        for target in range(7):
            source = lane + target - (3 + side)
            if 0 <= source < len(band):
                image[target, :plane] = band[source, :plane]
    return image
