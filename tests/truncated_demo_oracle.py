"""Independent reverse derivatives of one three-row demonstration mean loss."""

from dataclasses import dataclass
from math import exp, log, tanh


@dataclass(frozen=True, slots=True)
class DemoOracle:
    """Vectors follow wi, wr, bh, wo0, wo1, bo0, bo1 order. Hidden is post-row."""

    loss: float
    gradients: tuple[float, ...]
    velocity: tuple[float, ...]
    parameters: tuple[float, ...]
    probabilities: tuple[tuple[float, float], ...]
    hidden: tuple[float, ...]


def demo_oracle(span: int) -> DemoOracle:
    """Keep all three states in the forward pass and cut credit between windows."""
    if type(span) is not int or span not in (1, 2, 3):
        raise ValueError("expected a native demonstration span of 1, 2 or 3")

    initial = (0.5, 0.5, 0.125, 0.5, -0.5, 1 / 32, -1 / 32)
    wi, wr, bh, wo0, wo1, bo0, bo1 = initial
    rows = ((0.5, 0), (-0.25, 1), (0.75, 0))
    states = [0.0]
    probabilities: list[tuple[float, float]] = []
    loss = 0.0
    for x, label in rows:
        hidden = tanh(wi * x + wr * states[-1] + bh)
        states.append(hidden)
        left, right = exp(wo0 * hidden + bo0), exp(wo1 * hidden + bo1)
        total = left + right
        scores = (left / total, right / total)
        probabilities.append(scores)
        loss -= log(scores[label])

    # Differentiate the one episode mean. The short tail has the same per-row
    # coefficient as the full windows, even when it contains only one row.
    gi = gr = gb = go0 = go1 = gbo0 = gbo1 = 0.0
    carry = 0.0
    for t in reversed(range(len(rows))):
        if (t + 1) % span == 0:
            carry = 0.0
        x, label = rows[t]
        previous, hidden = states[t], states[t + 1]
        p0, p1 = probabilities[t]
        d0 = (p0 - float(label == 0)) / len(rows)
        d1 = (p1 - float(label == 1)) / len(rows)
        go0 += d0 * hidden
        go1 += d1 * hidden
        gbo0 += d0
        gbo1 += d1

        local = (wo0 * d0 + wo1 * d1 + carry) * (1.0 - hidden * hidden)
        gi += local * x
        # A detached input still multiplies the local recurrent weight.
        gr += local * previous
        gb += local
        carry = wr * local

    gradients = (gi, gr, gb, go0, go1, gbo0, gbo1)
    prior = (1, -2, 3, 4, -4, 5, -5)
    velocity = tuple(g + 0.5 * (v / 64) for g, v in zip(gradients, prior, strict=True))
    updated = tuple(p - v / 8 for p, v in zip(initial, velocity, strict=True))
    return DemoOracle(
        loss / len(rows), gradients, velocity, updated, tuple(probabilities), tuple(states[1:])
    )
