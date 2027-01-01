"""Only 1x1 scripted scalar evaluations. Never invoke a model or energy kernel."""

from unittest.mock import patch

import numpy as np
import pytest

from src.core import coupled_iteration_trace as trace
from src.core.coupled_energy import CoupledEvaluation, CoupledParameters
from src.core.coupled_inference import CoupledInferencePolicy


def scalar(x: float):
    return np.array([[x]], dtype=np.float64)


P = CoupledParameters((scalar(0),), (scalar(0),), scalar(0), scalar(0))
FIXED = CoupledInferencePolicy(gradient_tolerance=None)
RESIDUAL = CoupledInferencePolicy(2, None, 0.2)


def sample(loss: float, penalty: float, gradient: float = 1.0):
    return CoupledEvaluation(loss + penalty, loss, (penalty,), (scalar(gradient),), P)


def scripted(owner, events, *, policy=FIXED, steps=3, role="train", rate=1.0):
    with (
        patch.object(trace, "feedforward_latents", return_value=(scalar(0),)) as initialize,
        patch.object(trace, "evaluate_coupled", side_effect=events) as evaluate,
    ):
        try:
            return owner.run(
                P,
                scalar(1),
                scalar(0),
                (1.0,),
                role=role,
                max_steps=steps,
                learning_rate=rate,
                policy=policy,
            )
        finally:
            assert initialize.call_count == int(bool(events))
            assert evaluate.call_count == len(events)
            if events:
                assert owner.report is not None
                assert sum(row.evaluation_attempted for row in owner.report.iterations) == len(
                    events
                )


def test_shared_prefix_retains_rising_penalty_and_does_not_recompute():
    events = [sample(5.0, 0.0), sample(3.0, 1.0), sample(2.0, 1.5)]
    fixed = trace.TrainIterationTrace()
    bounded = trace.TrainIterationTrace()
    end = sample(1.0, 2.0)
    full = scripted(fixed, events + [end])
    early = scripted(bounded, events, policy=RESIDUAL)
    assert full.evaluation is end and early.evaluation is events[-1]
    assert full.diagnostics.reason == "max_steps"
    assert early.diagnostics.reason == "relative_energy_tolerance"
    assert fixed.report is not None and bounded.report is not None
    assert fixed.report.iterations[:3] == bounded.report.iterations
    assert bounded.report.policy == RESIDUAL
    assert bounded.report.dtype == "float64"
    assert bounded.report.latent_shapes == ((1, 1),)
    assert bounded.report.input_shape == (1, 1)
    assert bounded.report.gradient_norm_evaluations == 3
    assert bounded.report.energy_comparisons == 2
    assert bounded.report.iterations[2].parts == trace.EnergyParts(2.0, (1.5,), 3.5)


@pytest.mark.parametrize(
    "last,reason,returned",
    [
        (sample(2.0, 2.0), "energy_increase", True),
        (FloatingPointError(), "numerical_failure", False),
        (sample(float("inf"), 0.0), "numerical_failure", True),
    ],
)
def test_reject_without_replacing_accepted_evaluation(last, reason, returned):
    owner = trace.TrainIterationTrace()
    previous = sample(2.0, 0.5)
    result = scripted(owner, [sample(3.0, 0.0), previous, last])
    assert result.diagnostics.reason == reason and result.diagnostics.used_fallback
    assert result.evaluation is previous
    assert result.latents[0].item() == -1
    assert owner.report is not None
    initial, accepted, rejected = owner.report.iterations
    assert (initial.status, accepted.status, rejected.status) == ("initial", "accepted", "rejected")
    assert rejected.evaluation_attempted and rejected.evaluation_returned is returned
    assert rejected.parts == (
        trace.EnergyParts(2.0, (2.0,), 4.0) if reason == "energy_increase" else None
    )


def test_nonfinite_candidate_never_calls_evaluator_again():
    owner = trace.TrainIterationTrace()
    result = scripted(owner, [sample(3.0, 0.0, 1e308)], rate=2.0)
    assert result.diagnostics.reason == "nonfinite_candidate"
    assert owner.report is not None
    assert owner.report.iterations[-1] == trace.Iteration(1, "rejected", False, False, None)


@pytest.mark.parametrize("prefix", [[], [sample(3.0, 0.0)]])
def test_primary_error_preserved_with_paid_prefix_and_no_retry(prefix):
    owner = trace.TrainIterationTrace()
    error = ValueError("scripted")
    with pytest.raises(ValueError, match="scripted") as caught:
        scripted(owner, [*prefix, error])
    assert caught.value is error
    report = owner.report
    assert report is not None
    assert report.status == "failed" and report.diagnostics is None
    assert report.iterations[-1].evaluation_attempted
    assert not report.iterations[-1].evaluation_returned
    with pytest.raises(ValueError, match="already used"):
        scripted(owner, [])
    assert owner.report is report


@pytest.mark.parametrize(
    "options", [{"role": "final_test"}, {"steps": 65}, {"steps": 1, "policy": RESIDUAL}]
)
def test_invalid_request_never_initializes(options):
    with pytest.raises(ValueError):
        scripted(trace.TrainIterationTrace(), [], **options)
