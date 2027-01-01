"""Check dense training work at the kernel boundaries, including candidate validation."""

from unittest.mock import Mock

import numpy as np
import pytest

from src.core import coupled_predictive_coding as coupled
from src.core import matched_backprop as bp
from src.core.coupled_circadian_predictive_coding import (
    CoupledCircadianConfig,
    CoupledCircadianPredictiveCodingNetwork,
)


def test_dense_work_per_row_and_neutral_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    features = np.array([[-0.8, 0.2], [0.3, -0.6]], dtype=np.float64)
    targets = np.array([[0.0], [1.0]], dtype=np.float64)
    pc = coupled.CoupledPredictiveCodingNetwork(2, (12, 8), seed=41)
    neutral = CoupledCircadianPredictiveCodingNetwork(
        2, (12, 8), seed=41, config=CoupledCircadianConfig.matched_pc_control()
    )
    gated = CoupledCircadianPredictiveCodingNetwork(2, (12, 8), seed=41)
    initial = pc.snapshot_parameters()
    backprop = bp.MatchedBackpropNetwork(initial)

    # One full evaluation predicts each layer, propagates through the hidden
    # states and forms every weight gradient. Input gradients are omitted.
    hidden = sum(weight.size for weight in initial.hidden_weights)
    forward = hidden + initial.output_weight.size
    propagation = forward - initial.hidden_weights[0].size
    full = forward + propagation + forward
    assert (hidden, forward, propagation, full) == (120, 128, 104, 360)

    bp_gradient = Mock(wraps=bp.evaluate_matched_backprop)
    bp_start = Mock(wraps=bp.feedforward_latents)
    monkeypatch.setattr(bp, "evaluate_matched_backprop", bp_gradient)
    monkeypatch.setattr(bp, "feedforward_latents", bp_start)
    backprop.train_epoch(features, targets, 0.03)
    # Each BP evaluation already includes its own hidden forward pass.
    assert bp_gradient.call_count == bp_start.call_count == 2
    bp_work = bp_gradient.call_count * full
    assert bp_work == 720

    gradient = Mock(wraps=coupled.evaluate_coupled)
    start = Mock(wraps=coupled.feedforward_latents)
    monkeypatch.setattr(coupled, "evaluate_coupled", gradient)
    monkeypatch.setattr(coupled, "feedforward_latents", start)
    for model in (pc, neutral, gated):
        gradient.reset_mock()
        start.reset_mock()
        model.train_epoch(features, targets, 0.03, 4, 0.2)
        # Four inference steps, the relaxed gradient and the candidate check.
        assert (start.call_count, gradient.call_count) == (1, 6)
        work = start.call_count * hidden + gradient.call_count * full
        assert work == 2280
        assert 6 * work == 19 * bp_work

    expected = pc.snapshot_parameters()
    actual = neutral.snapshot_parameters()
    for left, right in zip(expected.hidden_weights, actual.hidden_weights, strict=True):
        np.testing.assert_array_equal(left, right)
    for left, right in zip(expected.hidden_biases, actual.hidden_biases, strict=True):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(expected.output_weight, actual.output_weight)
    np.testing.assert_array_equal(expected.output_bias, actual.output_bias)
    np.testing.assert_array_equal(neutral.get_plasticity_state(), np.ones(8))
    assert np.any(gated.get_plasticity_state() < 1.0)
