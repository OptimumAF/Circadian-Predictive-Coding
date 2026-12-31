"""Synthetic public frames for the learned acquisition gate."""

import numpy as np
import pytest

from src.adapters.minigrid_gate_pixels import WIDTH, gate_pixels
from src.core.minigrid_key_door import MISSION
from src.infra.minigrid_key_door import encode_key_door_observation


def _encode(image, direction=0):
    return encode_key_door_observation(dict(image=image, direction=direction, mission=MISSION))


@pytest.mark.parametrize("row", range(7))
def test_every_row_and_column_can_supply_evidence_on_the_first_or_repeated_frame(row):
    image = np.zeros((7, 7, 3), dtype=np.uint8)
    for x in range(7):
        image[x, row] = (4, 5, 1 + x % 2)
        normal, mirror = gate_pixels(_encode(image))
        assert len(normal) == len(mirror) == WIDTH == 41
        assert normal[:7] == tuple(float(i == x) for i in range(7))
        assert normal[7:14] == (normal[:7] if row == 6 else (0.0,) * 7)
        assert mirror[:7] == normal[:7][::-1]
        assert gate_pixels(_encode(image, 3)) == (normal, mirror)
        image[x, row] = (4, 5, 0)
        assert gate_pixels(_encode(image))[0][:14] == (0.0,) * 14
        image[x, row] = (4, 5, 1 + x % 2)
        assert gate_pixels(_encode(image)) == (normal, mirror)
        image[x, row] = (0, 0, 0)


def test_mirror_swaps_rows_and_includes_carried_key_and_nearby_objects():
    image = np.zeros((7, 7, 3), dtype=np.uint8)
    image[0, 1] = (5, 2, 0)
    image[2, 6] = (1, 0, 0)
    image[3, 6] = (5, 0, 0)
    image[4, 6] = (4, 5, 2)
    image[3, 5] = (2, 4, 0)
    normal, mirror = gate_pixels(_encode(image))
    assert gate_pixels(_encode(image[::-1].copy())) == (mirror, normal)
    assert normal[14:21] == (1, 0, 0, 1, 0, 0, 0)
    assert normal[21:] == (1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0)
    image[3, 5] = (8, 1, 0)
    assert gate_pixels(_encode(image))[0][-5:] == (0, 0, 0, 0, 1)
