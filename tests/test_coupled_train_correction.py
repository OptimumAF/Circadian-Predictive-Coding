"""Literal TRAIN correction controls. Neither real numerical port may run."""

from unittest.mock import patch

import numpy as np
import pytest

from src.core import coupled_iteration_trace as trace
from src.core.coupled_energy import CoupledEvaluation, CoupledParameters
from src.core.coupled_inference import CoupledInferencePolicy


def previous():
    return np.array([[1.0, 3.0], [5.0, 7.0]]), np.array([[2.0], [4.0]])


def current():
    return np.array([[10.0, 11.0]]), np.array([[12.0]])


def inert():
    return CoupledParameters(
        (np.zeros((1, 2)), np.zeros((2, 1))),
        (np.zeros((1, 2)), np.zeros((1, 1))),
        np.zeros((1, 1)),
        np.zeros((1, 1)),
    )


def event(energy, gradients):
    return CoupledEvaluation(energy, energy, (0.0, 0.0), gradients, inert())


def history():
    # At rate one the two row displacements average to (2, -3) and (-1).
    delta = (np.array([[-1.0, 2.0], [-3.0, 4.0]]), np.array([[-2.0], [4.0]]))
    return [event(4.0, delta), event(3.0, delta)]


def run(owner, hidden, events, *, target=0.0, forward=1, role="train", **kwargs):
    rows = len(hidden[0])
    x = np.zeros((rows, 1))
    y = np.full((rows, 1), target)
    params = inert()
    with (
        patch.object(trace, "feedforward_latents", return_value=hidden) as start,
        patch.object(trace, "evaluate_coupled", side_effect=events) as evaluate,
    ):
        try:
            result = owner.run(
                params,
                x,
                y,
                (1.0,) * len(hidden),
                role=role,
                learning_rate=1.0,
                max_steps=max(1, len(events) - 1),
                policy=CoupledInferencePolicy(gradient_tolerance=None),
                **kwargs,
            )
        finally:
            assert start.call_count == forward
            assert evaluate.call_count == len(events)
            if forward:
                start.assert_called_once_with(params, x)
            if events:
                assert owner.report is not None
                assert sum(i.evaluation_attempted for i in owner.report.iterations) == len(events)
                np.testing.assert_array_equal(
                    evaluate.call_args_list[0].args[2], np.full((rows, 1), target)
                )
        return result, evaluate.call_args_list[0].args[3]


def fitted():
    source = trace.TrainIterationTrace()
    run(source, previous(), history(), fit_correction=True)
    return source


def work(owner, operation, rows):
    charge = owner.correction_work
    assert charge is not None
    assert (charge.operation, charge.rows, charge.widths, charge.elements) == (
        operation,
        rows,
        (2, 1),
        3 * rows,
    )


def rejected(source, **kwargs):
    consumer = trace.TrainIterationTrace()
    with pytest.raises(ValueError):
        run(consumer, current(), [], forward=0, initializer_from=source, **kwargs)
    assert consumer.correction_work is None


def test_fit_preserves_baseline_and_applies_detached_layer_means_before_current_targets():
    base, source = trace.TrainIterationTrace(), trace.TrainIterationTrace()
    expected, _ = run(base, previous(), history())
    old = previous()
    fitted_result, _ = run(source, old, history(), fit_correction=True)
    assert base.correction_work is None
    assert base.report == source.report
    assert expected.diagnostics == fitted_result.diagnostics
    assert fitted_result.diagnostics.reason == "max_steps"
    work(source, "fit", 2)
    for original, final, baseline, pin in zip(
        old, fitted_result.latents, expected.latents, previous(), strict=True
    ):
        np.testing.assert_array_equal(original, pin)
        np.testing.assert_array_equal(final, baseline)
        original.fill(99.0)
        final.fill(-99.0)

    for target in (0.0, 1.0):
        consumer = trace.TrainIterationTrace()
        raw = current()
        events = [event(3.0, current()), event(2.0, current())]
        result, initial = run(consumer, raw, events, initializer_from=source, target=target)
        np.testing.assert_array_equal(initial[0], [[12.0, 8.0]])
        np.testing.assert_array_equal(initial[1], [[11.0]])
        for value, pin in zip(raw, current(), strict=True):
            np.testing.assert_array_equal(value, pin)
        assert result.diagnostics.energy_evaluations == 2
        assert result.evaluation is events[-1]
        work(consumer, "apply", 1)
        work(source, "fit", 2)


def test_rejected_proposal_after_an_accepted_step_cannot_seed_another_trace():
    source = trace.TrainIterationTrace()
    result, _ = run(source, previous(), [*history(), event(5.0, previous())], fit_correction=True)
    assert result.diagnostics.accepted_steps == 1
    assert result.diagnostics.used_fallback and result.diagnostics.reason == "energy_increase"
    assert source.correction_work is None
    rejected(source)


def test_failed_fit_trace_is_unavailable_and_keeps_paid_attempt():
    source = trace.TrainIterationTrace()
    error = ValueError("scripted proposal")
    with pytest.raises(ValueError) as caught:
        run(source, previous(), [history()[0], error], fit_correction=True)
    assert caught.value is error
    assert source.report is not None and source.report.status == "failed"
    assert not source.report.iterations[-1].evaluation_returned
    assert source.correction_work is None
    rejected(source)


def test_ordinary_completed_trace_is_not_a_fitted_source():
    source = trace.TrainIterationTrace()
    run(source, previous(), history())
    rejected(source)


def test_invalid_use_is_refused_before_any_forward():
    source = fitted()
    rejected(source, fit_correction=True)
    rejected(None, role="probe_train", fit_correction=True)
    rejected(source, role="final_test")
    rejected(None, fit_correction=1)
    rejected(trace.TrainIterationTrace())
    rejected(object())
    owner = trace.TrainIterationTrace()
    with pytest.raises(ValueError):
        run(owner, current(), [], forward=0, initializer_from=owner)
    assert owner.correction_work is None


def test_incompatible_layers_fail_before_application_or_energy():
    source = fitted()
    first, second = current()
    for hidden in (
        (first,),
        (second, first),
        (first.astype(np.float32), second),
        (first, np.array([[np.nan]])),
        (first, np.zeros((2, 1))),
        (first, second.ravel()),
    ):
        consumer = trace.TrainIterationTrace()
        with pytest.raises(ValueError):
            run(consumer, hidden, [], initializer_from=source)
        assert consumer.correction_work is None and consumer.report is None


def test_addition_overflow_keeps_reservation_without_calling_evaluator():
    source, consumer = trace.TrainIterationTrace(), trace.TrainIterationTrace()
    gradient = (np.array([[-1e308, 0.0]]), np.zeros((1, 1)))
    run(source, current(), [event(3.0, gradient), event(2.0, current())], fit_correction=True)
    work(source, "fit", 1)
    raw = (np.array([[1e308, 0.0]]), np.zeros((1, 1)))
    with pytest.raises(FloatingPointError):
        run(consumer, raw, [], initializer_from=source)
    work(consumer, "apply", 1)
    assert consumer.report is None


def test_initial_energy_error_after_application_retains_both_charges():
    source, consumer = fitted(), trace.TrainIterationTrace()
    error = ValueError("scripted initial failure")
    with pytest.raises(ValueError) as caught:
        run(consumer, current(), [error], initializer_from=source)
    assert caught.value is error
    work(source, "fit", 2)
    work(consumer, "apply", 1)
    assert consumer.report is not None and consumer.report.status == "failed"
    assert not consumer.report.iterations[0].evaluation_returned
