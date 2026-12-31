"""Expose one side-door glimpse on a turn after the key has been picked up and realigned."""

import numpy as np

from src.adapters.minigrid_exit_bend import split_view
from src.adapters.minigrid_exit_memory import Bits
from src.adapters.minigrid_exit_sensor import _pixel
from src.adapters.minigrid_exit_shutter import _heading
from src.adapters.minigrid_return_gru import Observation
from src.core.minigrid_key_door import _public_image


def _screen(obs: Observation, reveal: bool) -> tuple[Observation, Bits]:
    """Cover remote and side locks with a local wall. Keep the front interaction pixel."""
    image = _public_image(obs)
    result = list(obs)
    signal = [0.0, 0.0]
    doors = np.argwhere((image[:, :, 0] == 4) & (image[:, :, 2] != 0))
    for x, y in doors:
        if (x, y) == (3, 5):
            continue
        if x in (2, 4) and y < 6:
            signal[int(x == 4)] = 1.0
            if reveal:
                continue
        # Out-of-bounds padding can be grey even in a yellow room. Sample
        # the wall nearest the observer, independent of the hidden exit side.
        walls = np.argwhere(image[:, :, 0] == 2)
        if not len(walls):
            raise ValueError("no nearby wall to cover closed door")
        a, b = walls[np.argmin(np.abs(walls - (3, 6)).sum(axis=1))]
        result[_pixel(int(x), int(y))] = obs[_pixel(int(a), int(b))]
    return tuple(result), tuple(signal)


class LateView:
    """Use a fresh shutter per episode. Pickup alone cannot expose an exit."""

    def __init__(self) -> None:
        self._initial: int | None = None
        self._previous: int | None = None
        self._aligned = False
        self._spent = False

    def __call__(self, obs: Observation) -> Observation:
        holding = _public_image(obs)[3, 6, 0] == 5
        heading = _heading(obs[-1])
        if self._initial is None:
            self._initial = heading
        reveal = self._aligned and holding and heading != self._previous and not self._spent
        sensed, bits = _screen(obs, bool(reveal))
        if reveal and any(bits):
            self._spent = True
        if not holding:
            self._aligned = False
        elif heading == self._initial:
            self._aligned = True
        self._previous = heading
        return sensed


def split_late(obs: Observation, initial: int) -> tuple[Observation, Bits, int]:
    """Separate left/right evidence from the central stream on a shuttered frame."""
    masked, bits = _screen(obs, False)
    holding = _public_image(obs)[3, 6, 0] == 5
    return masked, bits, split_view(masked, initial)[2] + 64 * int(holding)
