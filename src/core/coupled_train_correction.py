"""Detached binary TRAIN latent offsets for the optional iteration trace.

Fit from accepted and feedforward hidden matrices, then shift a fresh pass.
No targets, learner updates, inference decisions, role admission or IO here.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from src.core.coupled_energy import Array, _matrix

Offsets = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class CorrectionWork:
    """Geometry charged before arithmetic, even if a later operation fails."""

    operation: Literal["fit", "apply"]
    rows: int
    widths: tuple[int, ...]

    @property
    def elements(self) -> int:
        return self.rows * sum(self.widths)


def _widths(latents: tuple[Array, ...], rows: int) -> tuple[int, ...]:
    if type(latents) is not tuple or not latents:
        raise ValueError("expected hidden layers for TRAIN correction")
    for layer in latents:
        _matrix(layer, "hidden latents")
        if layer.shape[0] != rows:
            raise ValueError("hidden batch differs from TRAIN inputs")
    return tuple(layer.shape[1] for layer in latents)


def fit_work(initial: tuple[Array, ...], final: tuple[Array, ...], rows: int) -> CorrectionWork:
    widths = _widths(initial, rows)
    if _widths(final, rows) != widths:
        raise ValueError("final hidden widths must match the feedforward pass")
    return CorrectionWork("fit", rows, widths)


def apply_work(initial: tuple[Array, ...], offsets: Offsets, rows: int) -> CorrectionWork:
    widths = _widths(initial, rows)
    if tuple(map(len, offsets)) != widths:
        raise ValueError("hidden widths differ from the fitted TRAIN correction")
    return CorrectionWork("apply", rows, widths)


def fit_offsets(initial: tuple[Array, ...], final: tuple[Array, ...]) -> Offsets:
    # A tuple of native scalars keeps neither per-example arrays nor aliases to the result.
    with np.errstate(over="raise", invalid="raise"):
        return tuple(
            tuple((end - start).mean(axis=0).tolist())
            for start, end in zip(initial, final, strict=True)
        )


def apply_offsets(initial: tuple[Array, ...], offsets: Offsets) -> tuple[Array, ...]:
    # All layers use the original feedforward tuple. Never propagate a shift twice.
    with np.errstate(over="raise", invalid="raise"):
        return tuple(z + shift for z, shift in zip(initial, offsets, strict=True))
