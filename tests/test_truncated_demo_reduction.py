"""Scalar-only checks for the three-label supervised demonstration oracle."""

from math import isclose, isfinite, log
from typing import Any

import pytest
import truncated_demo_oracle as demo

_INITIAL = (0.5, 0.5, 0.125, 0.5, -0.5, 1 / 32, -1 / 32)
_PRIOR = (1, -2, 3, 4, -4, 5, -5)


def _same(left: float, right: float) -> bool:
    return isclose(left, right, rel_tol=0.0, abs_tol=1e-14)


def test_cuts_preserve_all_row_mean_and_one_momentum_update() -> None:
    singles, split, full = (demo.demo_oracle(span) for span in (1, 2, 3))
    assert len(full.hidden) == 3 and all(isfinite(h) for h in full.hidden)
    for p0, p1 in full.probabilities:
        assert 0 < p0 < 1 and 0 < p1 < 1 and _same(p0 + p1, 1.0)
    first, second, tail = (
        -log(row[label]) for row, label in zip(full.probabilities, (0, 1, 0), strict=True)
    )
    prefix_mean = (first + second) / 2
    mean = (first + second + tail) / 3
    # A length-two window and a singleton cannot have equal weight.
    assert not _same(split.loss, (prefix_mean + tail) / 2)
    assert not _same(split.loss, prefix_mean)

    for result in (singles, split, full):
        assert result.hidden == full.hidden
        assert result.probabilities == full.probabilities
        assert _same(result.loss, mean)
        assert result.gradients[3:] == full.gradients[3:]
        _, _, _, wo0, wo1, bo0, bo1 = result.gradients
        assert _same(wo0, -wo1) and _same(bo0, -bo1)
        for initial, old, grad, velocity, updated in zip(
            _INITIAL, _PRIOR, result.gradients, result.velocity, result.parameters, strict=True
        ):
            assert isfinite(grad) and isfinite(velocity) and isfinite(updated)
            assert _same(velocity - grad, old / 128)
            assert _same(initial - updated, velocity / 8)

    # With zero initial state, the first row contributes no local wr derivative.
    # Restoring only the first credit edge changes wi but leaves wr unchanged.
    assert not _same(singles.gradients[0], split.gradients[0])
    assert _same(singles.gradients[1], split.gradients[1])
    assert not _same(split.gradients[1], full.gradients[1])


class _Span(int):
    pass


@pytest.mark.parametrize("span", [False, True, _Span(2), 2.0, "3", -1, 0, 4])
def test_invalid_span_stops_before_scalar_forward(
    span: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(demo, "tanh", lambda _: pytest.fail("entered scalar recurrence"))
    with pytest.raises(ValueError):
        demo.demo_oracle(span)
