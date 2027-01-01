"""Opt-in binary TRAIN trace with an optional prior-call latent correction."""

from dataclasses import dataclass
from math import isfinite

from src.core import coupled_train_correction as correction
from src.core.coupled_energy import (
    Array,
    CoupledEvaluation,
    CoupledParameters,
    evaluate_coupled,
    feedforward_latents,
)
from src.core.coupled_inference import (
    CoupledInferenceDiagnostics,
    CoupledInferencePolicy,
    CoupledInferenceResult,
    _finite_number,
    _InferenceWork,
    _run_inference,
    _validate_policy,
)


@dataclass(frozen=True)
class EnergyParts:
    task_loss: float
    hidden_penalties: tuple[float, ...]
    energy: float


@dataclass(frozen=True)
class Iteration:
    step: int
    status: str
    evaluation_attempted: bool
    evaluation_returned: bool
    parts: EnergyParts | None


@dataclass(frozen=True)
class TraceReport:
    status: str
    max_steps: int
    rate: float
    policy: CoupledInferencePolicy
    precisions: tuple[float, ...]
    dtype: str
    input_shape: tuple[int, ...]
    latent_shapes: tuple[tuple[int, ...], ...]
    iterations: tuple[Iteration, ...]
    gradient_norm_evaluations: int
    energy_comparisons: int
    diagnostics: CoupledInferenceDiagnostics | None


class TrainIterationTrace:
    """One synchronous call. Keep scalar progress even when inference raises."""

    def __init__(self) -> None:
        self._started = False
        self.report: TraceReport | None = None
        self.correction_work: correction.CorrectionWork | None = None
        self._offsets: correction.Offsets | None = None

    def run(
        self,
        parameters: CoupledParameters,
        features: Array,
        targets: Array,
        precisions: tuple[float, ...],
        *,
        role: str,
        max_steps: int,
        learning_rate: float,
        policy: CoupledInferencePolicy,
        fit_correction: bool = False,
        initializer_from: "TrainIterationTrace | None" = None,
    ) -> CoupledInferenceResult:
        """Use only authorized ordinary TRAIN inputs. The role grants no permission."""
        if self._started:
            raise ValueError("trace already used")
        self._started = True
        if type(role) is not str or role != "train":
            raise ValueError("iteration trace requires TRAIN")
        if type(fit_correction) is not bool or (fit_correction and initializer_from is not None):
            raise ValueError("fit and application require separate TRAIN traces")
        offsets = None
        if initializer_from is not None:
            if type(initializer_from) is not TrainIterationTrace:
                raise ValueError("expected a TRAIN trace")
            offsets = initializer_from._offsets
            if offsets is None:
                raise ValueError("source trace has no fitted TRAIN correction")
        _validate_policy(policy)
        if type(max_steps) is not int or not policy.min_steps <= max_steps <= 64:
            raise ValueError("trace requires min_steps <= max_steps <= 64")
        rate = _finite_number(learning_rate, "learning_rate", positive=True)
        initial = feedforward_latents(parameters, features)
        if type(precisions) is not tuple or len(precisions) != len(initial):
            raise ValueError("expected one precision per hidden layer")
        for precision in precisions:
            _finite_number(precision, "precision", positive=True)
        if offsets is not None:
            self.correction_work = correction.apply_work(initial, offsets, len(features))
            initial = correction.apply_offsets(initial, offsets)
        work = _InferenceWork()
        samples: list[EnergyParts | None] = []
        diagnostics = None

        def observe(latents: tuple[Array, ...]) -> CoupledEvaluation:
            result = evaluate_coupled(parameters, features, targets, latents, precisions)
            # A nonfinite returned energy is classified by the original kernel.
            # Never serialize a nonfinite scalar or recompute the evaluation.
            parts = EnergyParts(result.task_loss, result.hidden_penalties, result.energy)
            samples.append(
                parts
                if all(
                    isfinite(x) for x in (parts.energy, parts.task_loss, *parts.hidden_penalties)
                )
                else None
            )
            return result

        try:
            final, evaluation, diagnostics = _run_inference(
                initial, observe, max_steps, rate, policy, _work=work
            )
        finally:
            # Numerical failure may leave the terminal attempt without a return,
            # or even without an energy call if the proposal itself overflowed.
            rows = []
            for step in range(work.attempted_steps + 1):
                if step == 0:
                    status = "initial"
                elif step <= work.accepted_steps:
                    status = "accepted"
                elif diagnostics is not None and diagnostics.used_fallback:
                    status = "rejected"
                else:
                    status = "incomplete"
                rows.append(
                    Iteration(
                        step,
                        status,
                        step < work.energy_evaluations,
                        step < work.energy_returns,
                        samples[step] if step < len(samples) else None,
                    )
                )
            self.report = TraceReport(
                "complete" if diagnostics is not None else "failed",
                max_steps,
                rate,
                policy,
                precisions,
                str(features.dtype),
                features.shape,
                tuple(z.shape for z in initial),
                tuple(rows),
                work.gradient_norm_evaluations,
                work.energy_comparisons,
                diagnostics,
            )
        if fit_correction and not diagnostics.used_fallback and diagnostics.accepted_steps > 0:
            self.correction_work = correction.fit_work(initial, final, len(features))
            self._offsets = correction.fit_offsets(initial, final)
        return CoupledInferenceResult(final, evaluation, diagnostics)
