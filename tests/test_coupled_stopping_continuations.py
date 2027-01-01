"""Prospective decision gates over invented scalar receipts only, with no inference loop."""

from dataclasses import replace

import pytest

from scripts.check_coupled_stopping_work import compare_phases
from src.core.coupled_inference import CoupledInferenceDiagnostics
from test_coupled_residual_admission import _compare
from test_coupled_stopping_work import _trace, _update


STOP = "relative_energy_tolerance"
REFUSALS = ("energy_increase", "nonfinite_candidate", "numerical_failure")


def receipt(
    attempts: int, reason: str, start: float, end: float = 0.0
) -> CoupledInferenceDiagnostics:
    return replace(
        _update(attempts, reason),
        initial_energy=start,
        final_energy=end,
        final_gradient_inf_norm=0.0,
    )


def test_six_accepted_cannot_exhaust_the_cap_after_less_than_two_misses():
    # One eligible check could miss, but the cap requires every check from 2 to 6 to miss.
    with pytest.raises(ValueError, match="mandatory residual checks"):
        _compare(receipt(6, "max_steps", 0.0015))


def test_a_return_at_three_can_follow_one_miss_but_four_requires_two():
    # The first acceptance may keep the initial energy. The drop can occur at
    # the second acceptance and the third can return on a plateau.
    first = _compare(receipt(3, STOP, 0.0015)).phases[0]
    assert first.residual.early_stops == first.residual.converged == 1
    assert first.residual.residual_checks == 27 and first.residual.cap_misses == 5
    assert first.residual.dense_macs is not None and not first.matched
    with pytest.raises(ValueError, match="mandatory residual checks"):
        _compare(receipt(4, STOP, 0.0015))


def test_a_sixth_step_hit_preserves_all_work_but_requires_one_fewer_miss_than_a_cap():
    # Four misses of 0.0011 each can fit, leaving room for an unchecked first
    # drop and an eligible tie at the last acceptance. Five misses cannot fit.
    late = receipt(6, STOP, 0.0045)
    first = _compare(late).phases[0]
    assert first.matched and not first.cap_only
    assert first.residual.accepted_steps == first.residual.attempted_steps == 36
    assert first.residual.converged == 1 and first.residual.early_stops == 0
    assert first.residual.cap_misses == 5 and first.residual.residual_checks == 30
    with pytest.raises(ValueError, match="mandatory residual checks"):
        _compare(replace(late, reason="max_steps"))


@pytest.mark.parametrize("reason", REFUSALS)
def test_a_fourth_proposal_refusal_still_requires_two_prior_misses(reason):
    # The rejected proposal cannot explain either previously accepted check.
    with pytest.raises(ValueError, match="mandatory residual checks"):
        _compare(receipt(4, reason, 0.0015))


@pytest.mark.parametrize("reason", REFUSALS)
def test_the_refused_proposal_itself_does_not_require_another_miss(reason):
    # Step one may stay level, followed by two accepted drops of 0.00125.
    # The fourth proposal fails before it reaches any residual check.
    pair = _compare(receipt(4, reason, 0.0025)).phases[0]
    work = pair.residual
    assert (work.attempted_steps, work.accepted_steps, work.residual_checks) == (34, 33, 27)
    assert work.latent_evaluations == 40 - int(reason == "nonfinite_candidate")
    assert work.gradient_norms == 39
    assert work.energy_comparisons == 33 + int(reason == "energy_increase")
    assert work.fallbacks == 1 and work.cap_misses == 5 and work.converged == 0
    assert work.dense_macs is None and not pair.matched


@pytest.mark.parametrize("reason", ["max_steps", "energy_increase"])
def test_fixed_arm_remains_free_to_continue_with_the_same_small_drop(reason):
    fixed = _trace("fixed6", (6,) * 18)
    residual = replace(fixed, mode="residual")
    tail = receipt(6, reason, 0.0015)
    fixed = replace(fixed, updates=(*fixed.updates[:-1], tail))
    first, middle, last = compare_phases(fixed, residual, fixed_steps=6).phases
    assert first.matched and middle.matched and last.cap_only
    assert last.fixed.attempted_steps == 36 and last.fixed.residual_checks == 0
    if reason == "energy_increase":
        assert last.fixed.fallbacks == 1 and last.fixed.accepted_steps == 35
        assert last.fixed.dense_macs is None and not last.matched
    else:
        assert last.fixed.fallbacks == 0 and last.fixed.accepted_steps == 36
        assert last.fixed.dense_macs is not None and last.matched


def test_even_a_large_absolute_decrease_can_cover_only_one_scaled_miss():
    # With final energy 10 the earlier divisors are all at least 10.
    first = _compare(receipt(3, STOP, 10.015, 10.0)).phases[0]
    assert first.residual.early_stops == 1
    with pytest.raises(ValueError, match="mandatory residual checks"):
        _compare(receipt(4, STOP, 10.015, 10.0))
