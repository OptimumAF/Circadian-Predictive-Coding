"""Pair completed A/B/A stopping diagnostics without scores, clocks or learner calls (#842)."""

from dataclasses import dataclass
from fractions import Fraction

from scripts import run_coupled_stopping_cost as stopping
from scripts.check_coupled_work_feasibility import fixed_work
from src.core.coupled_inference import CoupledInferenceDiagnostics

PHASE = stopping.dense.PHASE
BATCH = stopping.dense.BATCH
TOPOLOGY = (2, *stopping.dense.HIDDEN, 1)


@dataclass(frozen=True)
class StoppingTrace:
    """One declared stream and method, in arrival order, with no score fields."""

    seed: int
    method: str
    mode: str
    initial: str
    arrivals: tuple[tuple[str, str], ...]
    updates: tuple[CoupledInferenceDiagnostics, ...]


@dataclass(frozen=True)
class PhaseWork:
    attempted_steps: int
    accepted_steps: int
    latent_evaluations: int
    candidate_evaluations: int
    gradient_norms: int
    energy_comparisons: int
    residual_checks: int
    converged: int
    early_stops: int
    cap_misses: int
    fallbacks: int
    dense_macs: int | None


@dataclass(frozen=True)
class PhasePair:
    after: int
    fixed: PhaseWork
    residual: PhaseWork

    @property
    def matched(self) -> bool:
        """Compare successful dense work and shared guards. Residual checks are separate."""
        a, b = self.fixed, self.residual
        return (
            a.dense_macs is not None
            and a.dense_macs == b.dense_macs
            and a.gradient_norms == b.gradient_norms
            and a.energy_comparisons == b.energy_comparisons
        )

    @property
    def cap_only(self) -> bool:
        return self.residual.cap_misses == PHASE


@dataclass(frozen=True)
class WorkComparison:
    phases: tuple[PhasePair, PhasePair, PhasePair]

    @property
    def matched(self) -> bool:
        return all(pair.matched for pair in self.phases)


def _aligned_arrivals(arrivals: tuple[tuple[str, str], ...]) -> bool:
    contexts = "A" * PHASE + "B" * PHASE + "A" * PHASE
    if type(arrivals) is not tuple or len(arrivals) != len(contexts):
        return False
    seen: set[str] = set()
    for item, context in zip(arrivals, contexts, strict=True):
        if type(item) is not tuple or len(item) != 2:
            return False
        role, key = item
        if (
            type(role) is not str
            or role != context
            or type(key) is not str
            or not key.strip()
            or key in seen
        ):
            return False
        seen.add(key)
    return True


def _validate(trace: StoppingTrace, residual: bool, cap: int) -> None:
    if (
        type(trace) is not StoppingTrace
        or type(trace.seed) is not int
        or trace.seed < 0
        or type(trace.method) is not str
        or trace.method not in stopping.METHODS
        or type(trace.mode) is not str
        or trace.mode != ("residual" if residual else f"fixed{cap}")
        or type(trace.initial) is not str
        or len(trace.initial) != 64
        or any(c not in "0123456789abcdef" for c in trace.initial)
        or not _aligned_arrivals(trace.arrivals)
        or type(trace.updates) is not tuple
        or len(trace.updates) != len(trace.arrivals)
    ):
        raise ValueError("expected one complete aligned stopping trace")
    policy = stopping.policy("residual")[1] if residual else None
    for d in trace.updates:
        if (
            type(d) is not CoupledInferenceDiagnostics
            or type(d.reason) is not str
            or type(d.used_fallback) is not bool
            or any(
                type(count) is not int
                for count in (
                    d.attempted_steps,
                    d.accepted_steps,
                    d.energy_evaluations,
                    d.gradient_norm_evaluations,
                    d.energy_comparisons,
                )
            )
            or any(
                type(value) not in (int, float) or not 0 <= value < float("inf")
                for value in (d.initial_energy, d.final_energy, d.final_gradient_inf_norm)
            )
        ):
            raise ValueError("invalid stopping diagnostics")
        stopping._check(d, trace.mode, cap)
        if d.accepted_steps == 0 and d.initial_energy != d.final_energy:
            raise ValueError("a rejected first proposal must retain the initial energy")
        if policy is None or d.accepted_steps < policy.min_steps:
            continue
        # Every accepted drop is bounded by the full decrease, and each divisor
        # is at least max(1, final). Keep the loop's subtraction then division:
        # rounding these monotone operations preserves the upper bound.
        upper_drop = (d.initial_energy - d.final_energy) / max(1.0, d.final_energy)
        tolerance = policy.relative_energy_tolerance
        if tolerance is not None and upper_drop <= tolerance:
            if d.accepted_steps != policy.min_steps or d.reason != "relative_energy_tolerance":
                raise ValueError("must stop at the first eligible residual check")

        # Only the terminal convergence check can have succeeded. A rejected
        # proposal never adds a check, even when it ends inference.
        checks = d.accepted_steps - policy.min_steps + 1
        misses = checks - int(d.reason == "relative_energy_tolerance")
        if misses >= 2 and tolerance is not None:
            # The missed decreases sum to at most the total decrease, so at
            # least one is no larger than this exact share. Round it once
            # like the loop's subtraction, then divide by a lower bound on its
            # divisor. Both roundings are monotone, including at subnormals.
            decrease = Fraction(d.initial_energy) - Fraction(d.final_energy)
            upper_min_drop = float(decrease / misses) / max(1.0, d.final_energy)
            if upper_min_drop <= tolerance:
                raise ValueError("insufficient energy decrease to miss mandatory residual checks")


def _phase(updates: tuple[CoupledInferenceDiagnostics, ...], residual: bool) -> PhaseWork:
    fallbacks = sum(d.used_fallback for d in updates)
    # A failed evaluation can exit partway through a kernel. Keep counters but
    # withhold exact MACs even if both arms report the same fallback.
    macs = (
        None
        if fallbacks
        else BATCH * sum(fixed_work(TOPOLOGY, d.accepted_steps).coupled_per_row for d in updates)
    )
    return PhaseWork(
        attempted_steps=sum(d.attempted_steps for d in updates),
        accepted_steps=sum(d.accepted_steps for d in updates),
        latent_evaluations=sum(d.energy_evaluations for d in updates),
        candidate_evaluations=len(updates),
        gradient_norms=sum(d.gradient_norm_evaluations for d in updates),
        energy_comparisons=sum(d.energy_comparisons for d in updates),
        residual_checks=sum(max(0, d.accepted_steps - 1) for d in updates) if residual else 0,
        converged=sum(d.reason == "relative_energy_tolerance" for d in updates),
        early_stops=sum(
            d.reason == "relative_energy_tolerance" and d.accepted_steps < 6 for d in updates
        ),
        cap_misses=sum(d.reason == "max_steps" for d in updates) if residual else 0,
        fallbacks=fallbacks,
        dense_macs=macs,
    )


def compare_phases(
    fixed: StoppingTrace, residual: StoppingTrace, *, fixed_steps: int
) -> WorkComparison:
    """Use a predeclared fixed count. All three pairs must match for matched phase work."""
    if type(fixed_steps) is not int or not 2 <= fixed_steps <= 6:
        raise ValueError("expected fixed steps in 2..6")
    _validate(fixed, False, fixed_steps)
    _validate(residual, True, 6)
    if (fixed.seed, fixed.method, fixed.initial, fixed.arrivals) != (
        residual.seed,
        residual.method,
        residual.initial,
        residual.arrivals,
    ):
        raise ValueError("stopping traces differ in seed, method, initialization or arrivals")

    def pair(end: int) -> PhasePair:
        return PhasePair(
            end,
            _phase(fixed.updates[end - PHASE : end], False),
            _phase(residual.updates[end - PHASE : end], True),
        )

    return WorkComparison((pair(PHASE), pair(2 * PHASE), pair(3 * PHASE)))
