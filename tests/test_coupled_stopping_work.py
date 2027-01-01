"""Invented stopping receipts only. No stream, learner, clocks or saved results."""

from dataclasses import replace

import pytest

from scripts.check_coupled_stopping_work import StoppingTrace, compare_phases
from src.core.coupled_inference import CoupledInferenceDiagnostics


def _update(steps, reason="max_steps"):
    fallback = reason in ("energy_increase", "numerical_failure", "nonfinite_candidate")
    accepted = steps - int(fallback)
    return CoupledInferenceDiagnostics(
        reason,
        steps,
        accepted,
        1 + steps - int(reason == "nonfinite_candidate"),
        1 + accepted,
        accepted + int(reason == "energy_increase"),
        2.0,
        1.0 if accepted else 2.0,
        0.125,
        fallback,
    )


def _trace(mode, steps):
    return StoppingTrace(
        seed=7,
        method="pc",
        mode=mode,
        initial="a" * 64,
        arrivals=tuple((context, str(i)) for i, context in enumerate("AAAAAABBBBBBAAAAAA")),
        updates=tuple(
            _update(n, "relative_energy_tolerance" if mode == "residual" and n < 6 else "max_steps")
            for n in steps
        ),
    )


def test_balanced_early_and_late_work_matches_at_every_boundary():
    fixed = _trace("fixed4", [4] * 18)
    residual = _trace("residual", [2, 6, 3, 5, 4, 4] * 3)
    pairs = compare_phases(fixed, residual, fixed_steps=4)
    assert pairs.matched
    assert [p.after for p in pairs.phases] == [6, 12, 18]
    for p in pairs.phases:
        assert p.matched and not p.cap_only
        for work in (p.fixed, p.residual):
            assert work.attempted_steps == work.accepted_steps == 24
            assert work.latent_evaluations == work.gradient_norms == 30
            assert work.energy_comparisons == 24
            assert work.candidate_evaluations == 6
            # Independently count the three edges of 2 -> 12 -> 8 -> 1.
            assert work.dense_macs == 8 * (6 * 120 + 36 * 360)
        assert p.fixed.residual_checks == 0
        assert p.residual.residual_checks == 18
        assert p.residual.converged == p.residual.early_stops == 5
        assert p.residual.cap_misses == 1


def test_equal_total_cannot_cancel_per_phase_mismatch():
    pairs = compare_phases(
        _trace("fixed4", [4] * 18),
        _trace("residual", [2] * 6 + [6] * 6 + [4] * 6),
        fixed_steps=4,
    )
    assert not pairs.matched
    assert [p.matched for p in pairs.phases] == [False, False, True]
    assert sum(p.fixed.accepted_steps - p.residual.accepted_steps for p in pairs.phases) == 0


def test_cap_hits_and_convergence_on_last_step_are_distinct():
    fixed = _trace("fixed6", [6] * 18)
    residual = _trace("residual", [6] * 18)
    parts = compare_phases(fixed, residual, fixed_steps=6)
    assert parts.matched
    assert all(p.cap_only and not p.residual.early_stops for p in parts.phases)
    assert parts.phases[0].residual.dense_macs == 144000
    final = _update(6, "relative_energy_tolerance")
    updated = replace(residual, updates=residual.updates[:-1] + (final,))
    last = compare_phases(fixed, updated, fixed_steps=6).phases[-1]
    assert last.matched and not last.cap_only
    assert (last.residual.converged, last.residual.early_stops, last.residual.cap_misses) == (
        1,
        0,
        5,
    )


@pytest.mark.parametrize("reason", ["energy_increase", "numerical_failure", "nonfinite_candidate"])
def test_fallback_never_qualifies_even_with_equal_counters(reason):
    fixed = _trace("fixed2", [2] * 18)
    updates = (_update(1, reason),) + _trace("residual", [2] * 18).updates[1:]
    residual = replace(fixed, mode="residual", updates=updates)
    fixed = replace(fixed, updates=updates[:1] + fixed.updates[1:])
    first = compare_phases(fixed, residual, fixed_steps=2).phases[0]
    assert not first.matched
    assert first.residual.dense_macs is first.fixed.dense_macs is None
    assert first.residual.fallbacks == 1
    assert first.residual.latent_evaluations == 17 - int(reason == "nonfinite_candidate")
    assert first.residual.energy_comparisons == 10 + int(reason == "energy_increase")


@pytest.mark.parametrize("field", ["seed", "method", "initial", "arrivals", "updates", "mode"])
def test_incomplete_or_unpaired_trace_fails(field):
    fixed = _trace("fixed2", [2] * 18)
    residual = _trace("residual", [2] * 18)
    wrong = dict(
        seed=8,
        method="neutral_cpc",
        initial="b" * 64,
        arrivals=residual.arrivals[::-1],
        updates=residual.updates[:-1],
        mode="fixed2",
    )
    with pytest.raises(ValueError):
        compare_phases(fixed, replace(residual, **{field: wrong[field]}), fixed_steps=2)


@pytest.mark.parametrize("bad", [("B", "0"), ("A", "1"), ("A", " ")])
def test_even_shared_arrivals_must_have_the_declared_order_and_unique_ids(bad):
    fixed = _trace("fixed2", [2] * 18)
    arrivals = (bad,) + fixed.arrivals[1:]
    residual = _trace("residual", [2] * 18)
    with pytest.raises(ValueError):
        compare_phases(
            replace(fixed, arrivals=arrivals), replace(residual, arrivals=arrivals), fixed_steps=2
        )


@pytest.mark.parametrize(
    "invalid",
    [
        _update(1, "relative_energy_tolerance"),
        _update(7),
        _update(3),
        replace(_update(6), initial_energy=float("inf")),
        replace(_update(6), final_gradient_inf_norm=-0.1),
        replace(_update(6), accepted_steps=6.0),
        replace(_update(6), used_fallback=0),
        replace(_update(6), energy_evaluations=6),
        replace(_update(6), gradient_norm_evaluations=6),
        replace(_update(6), energy_comparisons=5),
        replace(_update(1, "energy_increase"), final_energy=1.0),
        replace(_update(6), final_energy=2.0),
    ],
)
def test_invalid_admission_and_work_fail(invalid):
    fixed = _trace("fixed6", [6] * 18)
    residual = _trace("residual", [6] * 18)
    with pytest.raises(ValueError):
        compare_phases(
            fixed, replace(residual, updates=(invalid,) + residual.updates[1:]), fixed_steps=6
        )
