"""Binary64 endpoint declarations only. No numeric trajectory or learner."""

from dataclasses import replace
import sys

import pytest
from test_coupled_residual_admission import _compare
from test_coupled_stopping_work import _update


_STOP = "relative_energy_tolerance"
# Adjacent binary64 values on either side of exactly twice the stored threshold.
_BELOW = 0.0019999999999999996
_EQUAL = 0.002
_ABOVE = 0.0020000000000000005
_TINY = 5e-324


def test_single_miss_keeps_the_legacy_guard_and_its_one_tick_successor():
    # The third accepted step may be a tie. Only the preceding eligible check had to miss.
    receipt = replace(_update(3, _STOP), initial_energy=0.001, final_energy=0.0)
    with pytest.raises(ValueError, match="first eligible residual check"):
        _compare(receipt)
    feasible = replace(receipt, initial_energy=0.0010000000000000002)
    phase = _compare(feasible).phases[0].residual
    assert phase.converged == phase.early_stops == 1


@pytest.mark.parametrize("initial", [_BELOW, _EQUAL])
def test_two_misses_cannot_spend_only_twice_the_threshold_or_less(initial):
    # Either total beats one threshold. Two strictly greater rounded drops cannot fit.
    receipt = replace(_update(4, _STOP), initial_energy=initial, final_energy=0.0)
    with pytest.raises(ValueError, match="mandatory residual checks"):
        _compare(receipt)


@pytest.mark.parametrize("final", [0.0, -0.0, _TINY])
def test_two_misses_can_land_at_zero_or_the_smallest_positive_endpoint(final):
    # Witness: unchanged first step, then 0.0010000000000000002, final, final.
    # Subtracting the smallest subnormal still rounds to the same strict miss.
    receipt = replace(_update(4, _STOP), initial_energy=_ABOVE, final_energy=final)
    phase = _compare(receipt).phases[0].residual
    assert phase.converged == phase.early_stops == 1
    assert phase.residual_checks == 28


def test_only_the_first_eligible_check_can_stop_a_subnormal_receipt():
    receipt = replace(_update(2, _STOP), initial_energy=_TINY, final_energy=0.0)
    assert _compare(receipt).phases[0].residual.early_stops == 1
    with pytest.raises(ValueError, match="first eligible residual check"):
        _compare(replace(_update(3, _STOP), initial_energy=_TINY, final_energy=0.0))


def test_late_convergence_has_only_four_required_misses():
    equal = replace(_update(6, _STOP), initial_energy=0.004, final_energy=0.0)
    with pytest.raises(ValueError, match="mandatory residual checks"):
        _compare(equal)
    # Two ulps above 4*t. The four integer multiples of this value's quarter
    # are all representable. Step one and the terminal check may both be ties.
    possible = replace(equal, initial_energy=0.004000000000000002)
    comparison = _compare(possible)
    assert comparison.matched and not comparison.phases[0].cap_only
    assert comparison.phases[0].residual.converged == 1


def test_dividing_the_exact_gap_before_rounding_can_land_on_an_even_tie():
    # For the stored t, u = 2**-62 is its ulp. The initial value is exactly
    # 3*t + 2*u. Removing u/2 gives a three-miss share of t + u/2, which
    # rounds to even t. Subtracting in binary64 first would lose u/2.
    receipt = replace(
        _update(5, _STOP),
        initial_energy=0.0030000000000000005,
        final_energy=float.fromhex("0x1p-63"),
    )
    with pytest.raises(ValueError, match="mandatory residual checks"):
        _compare(receipt)


def test_share_can_meet_the_tolerance_only_after_the_division_rounds():
    # The exact share is 8e12. Dividing by the final energy gives a ratio
    # strictly above the stored 0.001 but below its midpoint with the next float.
    receipt = replace(
        _update(4, _STOP),
        initial_energy=8_015_999_999_999_999.0,
        final_energy=7_999_999_999_999_999.0,
    )
    with pytest.raises(ValueError, match="mandatory residual checks"):
        _compare(receipt)


def test_large_scale_work_bound_neither_overflows_nor_uses_a_unit_divisor():
    high = float.fromhex("0x1p+1023")
    # A gap of 5/1024 of high beats one threshold but cannot pay five.
    # Scaling that gap by 1000 first would overflow a binary64 number.
    short = replace(_update(6), initial_energy=float.fromhex("0x1.014p+1023"), final_energy=high)
    with pytest.raises(ValueError, match="mandatory residual checks"):
        _compare(short)
    # A start at maximum finite permits five drops, for example through
    # 1.75, 1.5, 1.25 and 1.0625 times high after an unchecked first tie.
    possible = replace(short, initial_energy=sys.float_info.max)
    comparison = _compare(possible)
    assert comparison.matched and comparison.phases[0].cap_only
