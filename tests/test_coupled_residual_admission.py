"""Invented endpoint diagnostics for the prospective phase comparison only."""

from dataclasses import replace

import pytest

from scripts.check_coupled_stopping_work import StoppingTrace, WorkComparison, compare_phases
from src.core.coupled_inference import CoupledInferenceDiagnostics


def _compare(first: CoupledInferenceDiagnostics) -> WorkComparison:
    # Both arms arrive in the same order. Fixed work can legally continue on a plateau.
    fixed_update = CoupledInferenceDiagnostics("max_steps", 6, 6, 7, 7, 6, 1.0, 1.0, 0.25, False)
    fixed = StoppingTrace(
        seed=42,
        method="pc",
        mode="fixed6",
        initial="4b" * 32,
        arrivals=tuple((role, f"batch-{i}") for i, role in enumerate("AAAAAABBBBBBAAAAAA")),
        updates=(fixed_update,) * 18,
    )
    cap = replace(fixed_update, final_energy=0.75)
    residual = replace(fixed, mode="residual", updates=(first,) + (cap,) * 17)
    return compare_phases(fixed, residual, fixed_steps=6)


@pytest.mark.parametrize(
    "receipt",
    [
        CoupledInferenceDiagnostics("max_steps", 6, 6, 7, 7, 6, 1.0, 0.99951171875, 0.25, False),
        CoupledInferenceDiagnostics("max_steps", 6, 6, 7, 7, 6, 2.0, 1.998046875, 0.25, False),
        CoupledInferenceDiagnostics("max_steps", 6, 6, 7, 7, 6, 0.001, 0.0, 0.25, False),
        CoupledInferenceDiagnostics("max_steps", 6, 6, 7, 7, 6, 1.0, 1.0, 0.25, False),
        CoupledInferenceDiagnostics(
            "relative_energy_tolerance", 3, 3, 4, 4, 3, 1.0, 0.99951171875, 0.25, False
        ),
        CoupledInferenceDiagnostics(
            "energy_increase", 3, 2, 4, 3, 3, 1.0, 0.99951171875, 0.25, True
        ),
    ],
)
def test_continuation_is_impossible_even_if_all_decrease_was_in_one_step(receipt):
    with pytest.raises(ValueError, match="first eligible residual check"):
        _compare(receipt)


def test_first_eligible_stop_and_fixed_plateau_are_consistent():
    receipt = CoupledInferenceDiagnostics(
        "relative_energy_tolerance", 2, 2, 3, 3, 2, 1.0, 0.99951171875, 0.25, False
    )
    comparison = _compare(receipt)
    first = comparison.phases[0]
    assert first.fixed.accepted_steps == 36
    assert first.residual.converged == first.residual.early_stops == 1
    assert not first.matched
    assert all(pair.matched and pair.cap_only for pair in comparison.phases[1:])


@pytest.mark.parametrize(
    "receipt, checks",
    [
        (
            CoupledInferenceDiagnostics("nonfinite_candidate", 1, 0, 1, 1, 0, 1.0, 1.0, 0.25, True),
            0,
        ),
        (
            CoupledInferenceDiagnostics("numerical_failure", 2, 1, 3, 2, 1, 1.0, 1.0, 0.25, True),
            0,
        ),
        # One float above the tolerance: step two could still have missed it.
        (
            CoupledInferenceDiagnostics(
                "energy_increase", 3, 2, 4, 3, 3, 0.0010000000000000002, 0.0, 0.25, True
            ),
            1,
        ),
    ],
)
def test_possible_safety_refusals_still_withhold_dense_work(receipt, checks):
    first = _compare(receipt).phases[0]
    assert first.residual.fallbacks == 1
    assert first.residual.residual_checks == 25 + checks
    assert first.residual.dense_macs is None and not first.matched
