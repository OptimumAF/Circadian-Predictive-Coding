"""Central differences of local windows with the original numerical carry held fixed."""

from math import exp, log1p, tanh

import pytest

from truncated_demo_oracle import demo_oracle

_INITIAL = (0.5, 0.5, 0.125, 0.5, -0.5, 1 / 32, -1 / 32)
_ROWS = ((0.5, 0), (-0.25, 1), (0.75, 0))
_STEP = 2**-17


def _forward(
    parameters: tuple[float, ...], anchors: dict[int, float]
) -> tuple[float, tuple[float, ...]]:
    wi, wr, bh, wo0, wo1, bo0, bo1 = parameters
    hidden = 0.0
    states = []
    total = 0.0
    for row, (x, label) in enumerate(_ROWS):
        previous = anchors.get(row, hidden)
        hidden = tanh(wi * x + wr * previous + bh)
        states.append(hidden)
        logits = (wo0 * hidden + bo0, wo1 * hidden + bo1)
        total += log1p(exp(logits[1 - label] - logits[label]))
    return total / len(_ROWS), tuple(states)


@pytest.mark.parametrize(("span", "starts"), [(1, (1, 2)), (2, (2,)), (3, ())])
def test_detached_window_derivatives(span: int, starts: tuple[int, ...]) -> None:
    expected_loss, states = _forward(_INITIAL, {})
    # Recomputing these anchors with perturbed parameters would measure full
    # recurrent credit. Resetting them to zero would change the forward scores.
    anchors = {row: states[row - 1] for row in starts}
    actual = demo_oracle(span)
    assert actual.hidden == pytest.approx(states, abs=1e-14, rel=0)
    assert actual.loss == pytest.approx(expected_loss, abs=1e-14, rel=0)
    assert len(actual.gradients) == len(_INITIAL)

    for index, initial in enumerate(_INITIAL):
        plus = list(_INITIAL)
        minus = list(_INITIAL)
        plus[index] = initial + _STEP
        minus[index] = initial - _STEP
        high, _ = _forward(tuple(plus), anchors)
        low, _ = _forward(tuple(minus), anchors)
        derivative = (high - low) / (2 * _STEP)
        assert actual.gradients[index] == pytest.approx(derivative, abs=1e-9, rel=0)
