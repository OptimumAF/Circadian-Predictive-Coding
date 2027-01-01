"""Independent scalar forward sensitivities for the fixed #932 momentum fixture."""

from dataclasses import dataclass
from math import exp, log, tanh


@dataclass(frozen=True, slots=True)
class Oracle:
    """Seven-cell vectors use wi, wr, bh, wo0, wo1, bo0, bo1 order."""

    loss: float
    gradients: tuple[float, ...]
    velocity: tuple[float, ...]
    parameters: tuple[float, ...]
    probabilities: tuple[tuple[float, float], ...]


def oracle(cuts: tuple[int, ...]) -> Oracle:
    """Score one literal forward pass, cutting derivative carry only at declared edges."""
    if type(cuts) is not tuple or any(type(i) is not int for i in cuts) or cuts not in ((), (2,)):
        raise ValueError("only intact credit or a cut before row two is specified")

    initial = (0.5, 0.5, 0.125, 0.5, -0.5, 1 / 32, -1 / 32)
    wi, wr, bh, wo0, wo1, bo0, bo1 = initial
    # All scores see the only reward at t=2 with the same absolute discount.
    weight = 0.5**2 * 0.5
    h = di = dr = db = 0.0
    loss = gi = gr = gb = go = bias = 0.0
    probabilities: list[tuple[float, float]] = []
    for t, (x, action) in enumerate(((0.5, 0), (-0.25, 1), (0.75, 0))):
        if t in cuts:
            di = dr = db = 0.0
        previous = h
        h = tanh(wi * x + wr * previous + bh)
        slope = 1.0 - h * h
        # The local derivative wrt wr uses the numerical carry even at a cut.
        di = slope * (x + wr * di)
        dr = slope * (previous + wr * dr)
        db = slope * (1.0 + wr * db)

        gap = (wo0 * h + bo0) - (wo1 * h + bo1)
        p0 = 1.0 / (1.0 + exp(-gap))
        row = (p0, 1.0 - p0)
        probabilities.append(row)
        loss -= weight * log(row[action])
        # The binary logit derivatives have opposite signs.
        dg = weight * (p0 - float(action == 0))
        dh = dg * (wo0 - wo1)
        gi += dh * di
        gr += dh * dr
        gb += dh * db
        go += dg * h
        bias += dg

    gradients = (gi, gr, gb, go, -go, bias, -bias)
    # Old gradients are cleared. Only the prior velocity enters momentum.
    prior = (1, -2, 3, 4, -4, 5, -5)
    velocity = tuple(g + 0.5 * (v / 64) for g, v in zip(gradients, prior, strict=True))
    updated = tuple(p - v / 8 for p, v in zip(initial, velocity, strict=True))
    return Oracle(loss, gradients, velocity, updated, tuple(probabilities))
