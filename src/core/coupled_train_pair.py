"""Two-batch TRAIN with optional correction for an exclusively owned ordinary binary PC.

The caller supplies two authorized, ordered batches from one stream. No role
verification, persistent correction, retries, rollback of a committed first
update or automatic use by the ordinary learner is provided here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from src.core.coupled_energy import Array
from src.core.coupled_inference import (
    CoupledInferenceDiagnostics,
    CoupledInferencePolicy,
    _validate_policy,
)
from src.core.coupled_iteration_trace import TrainIterationTrace
from src.core.coupled_predictive_coding import CoupledPredictiveCodingNetwork, _positive_number
from src.core.coupled_train_correction import CorrectionWork

_Batch = tuple[Array, Array]


@dataclass(frozen=True, slots=True)
class UpdateReceipt:
    """Reached trace and subsequent candidate boundaries, including partial work."""

    trace_attempted: bool = True
    trace_returned: bool = False
    diagnostics: CoupledInferenceDiagnostics | None = None
    correction_work: CorrectionWork | None = None
    attempted_steps: int | None = None
    accepted_steps: int | None = None
    energy_evaluations: int | None = None
    energy_returns: int | None = None
    gradient_norm_evaluations: int | None = None
    energy_comparisons: int | None = None
    prepare_attempted: bool = False
    prepare_returned: bool = False
    publish_attempted: bool = False
    published: bool = False


@dataclass(frozen=True, slots=True)
class PairReceipt:
    started: bool = False
    updates: tuple[UpdateReceipt, ...] = ()
    complete: bool = False
    corrected: bool | None = None


def _progress(
    trace: TrainIterationTrace, returned: CoupledInferenceDiagnostics | None
) -> UpdateReceipt:
    # A fit can fail after the guarded loop returned. An application can fail
    # before it started. Neither outcome warrants another evaluation.
    row = UpdateReceipt(
        trace_returned=returned is not None,
        correction_work=trace.correction_work,
        diagnostics=returned,
    )
    report = trace.report
    if report is None:
        if returned is None:
            return row
        return replace(
            row,
            attempted_steps=returned.attempted_steps,
            accepted_steps=returned.accepted_steps,
            energy_evaluations=returned.energy_evaluations,
            gradient_norm_evaluations=returned.gradient_norm_evaluations,
            energy_comparisons=returned.energy_comparisons,
        )
    steps = report.iterations
    diag = returned if returned is not None else report.diagnostics
    return replace(
        row,
        diagnostics=diag,
        attempted_steps=len(steps) - 1,
        accepted_steps=(
            diag.accepted_steps if diag else sum(step.status == "accepted" for step in steps)
        ),
        energy_evaluations=sum(step.evaluation_attempted for step in steps),
        energy_returns=sum(step.evaluation_returned for step in steps),
        gradient_norm_evaluations=report.gradient_norm_evaluations,
        energy_comparisons=report.energy_comparisons,
    )


class TrainPair:
    """Single-use synchronous call. Only scalar receipts remain on this object."""

    __slots__ = ("_receipt",)

    def __init__(self) -> None:
        self._receipt = PairReceipt()

    @property
    def receipt(self) -> PairReceipt:
        return self._receipt

    def run(
        self,
        owner: CoupledPredictiveCodingNetwork,
        first: _Batch,
        second: _Batch,
        *,
        role: str,
        learning_rate: float,
        max_steps: int,
        inference_learning_rate: float,
        policy: CoupledInferencePolicy,
        corrected: bool = True,
    ) -> PairReceipt:
        """Publish each checked candidate once, retaining the first if the second fails.

        With corrected=False both traces start from their own feedforward passes.
        The second uses the first publication but receives no fitted offsets.
        """
        if self._receipt.started:
            raise ValueError("TRAIN pair already used")
        if type(corrected) is not bool:
            self._receipt = PairReceipt(started=True)
            raise ValueError("corrected must be a bool")
        self._receipt = PairReceipt(started=True, corrected=corrected)
        if type(role) is not str or role != "train":
            raise ValueError("pair requires TRAIN")
        if type(owner) is not CoupledPredictiveCodingNetwork:
            raise ValueError("pair requires an exact ordinary binary PC owner")
        if any(type(batch) is not tuple or len(batch) != 2 for batch in (first, second)):
            raise ValueError("expected two ordered (features, targets) tuples")
        rate = _positive_number(learning_rate, "learning_rate")
        inference_rate = _positive_number(inference_learning_rate, "inference_learning_rate")
        _validate_policy(policy)
        if type(max_steps) is not int or not policy.min_steps <= max_steps <= 64:
            raise ValueError("pair requires min_steps <= max_steps <= 64")

        def step(batch: _Batch, prior: TrainIterationTrace | None) -> TrainIterationTrace:
            features, targets = batch
            parameters = owner._parameters
            precisions = owner.precisions
            trace = TrainIterationTrace()
            prefix = self._receipt.updates

            def record(row: UpdateReceipt) -> None:
                self._receipt = replace(self._receipt, updates=(*prefix, row))

            def check_owner() -> None:
                if owner._parameters is not parameters or owner.precisions is not precisions:
                    raise ValueError("TRAIN pair owner changed")

            diagnostics = None
            record(UpdateReceipt())
            try:
                result = trace.run(
                    parameters,
                    features,
                    targets,
                    precisions,
                    role="train",
                    max_steps=max_steps,
                    learning_rate=inference_rate,
                    policy=policy,
                    fit_correction=corrected and prior is None,
                    initializer_from=prior,
                )
                diagnostics = result.diagnostics
            finally:
                row = _progress(trace, diagnostics)
                record(row)

            if diagnostics.used_fallback or diagnostics.accepted_steps < 1:
                raise ValueError("TRAIN pair requires accepted work without fallback")
            work = row.correction_work
            if corrected:
                if (
                    work is None
                    or work.operation != ("fit" if prior is None else "apply")
                    or (prior is None and trace._offsets is None)
                ):
                    raise ValueError("missing TRAIN correction")
            elif work is not None or trace._offsets is not None:
                raise ValueError("unexpected TRAIN correction")

            # Reuse the returned latent state and raw partials. The ordinary
            # candidate check includes its own energy evaluation outside the trace.
            gradients = result.evaluation.parameter_gradients
            check_owner()
            row = replace(row, prepare_attempted=True)
            record(row)
            candidate = owner._prepare_parameters(
                gradients, rate, features, targets, result.latents
            )
            row = replace(row, prepare_returned=True)
            record(row)
            check_owner()
            row = replace(row, publish_attempted=True)
            record(row)
            owner._publish_training_state(candidate, gradients)
            if owner._parameters is not candidate:
                raise ValueError("TRAIN pair publication mismatch")
            record(replace(row, published=True))
            return trace

        first_trace = step(first, None)
        step(second, first_trace if corrected else None)
        self._receipt = replace(self._receipt, complete=True)
        return self._receipt
