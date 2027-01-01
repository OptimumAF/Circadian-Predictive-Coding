"""Compare guarded fixed and residual stopping on fresh, matched A/B/A streams (#723)."""

import argparse
from collections.abc import Callable
from dataclasses import asdict
import json
from math import isfinite
import os
from pathlib import Path
from time import perf_counter_ns

from scripts import run_coupled_dense_work as dense
from src.adapters.coupled_attribution_pilot import build_stream
from src.app.coupled_attribution import AttributionBatch, _validated_batches
from src.core.binary_probability_scores import probability_scores
from src.core.coupled_energy import CoupledParameters, predict_coupled
from src.core.coupled_inference import CoupledInferenceDiagnostics, CoupledInferencePolicy
from src.core.coupled_predictive_coding import CoupledPredictiveCodingNetwork
from src.core.local_pilot_budget import PilotRequest, PilotResources, validate_local_pilot_request
from src.core.matched_backprop import MatchedBackpropNetwork
from src.shared.process_memory import ProcessRssSampler

SEEDS = ((109, 272301, 272302), (113, 272303, 272304), (127, 272305, 272306))
METHODS = ("pc", "neutral_cpc", "gated_cpc")
MODES = ("fixed2", "fixed6", "residual")
LIMITS = PilotResources(
    training_updates=486, environment_steps=0, replay_bytes=0, storage_bytes=1024**2
)
Guard = Callable[[], None]


def policy(mode: str) -> tuple[int, CoupledInferencePolicy]:
    if mode not in MODES:
        raise ValueError("unknown stopping mode")
    cap = 2 if mode == "fixed2" else 6
    return cap, CoupledInferencePolicy(
        min_steps=2,
        gradient_tolerance=None,
        relative_energy_tolerance=0.001 if mode == "residual" else None,
    )


def describe() -> dense.Row:
    return dict(
        study="P7.3-723",
        model_train_final=SEEDS,
        methods=METHODS,
        hidden=dense.HIDDEN,
        schedules={name: dict(cap=policy(name)[0], **asdict(policy(name)[1])) for name in MODES},
        order="Rotate schedules left by stream index, methods PC then neutral and active CPC.",
        train="A6/B6/A6, 8 rows per batch, one update per arrival, rates .03 parameter and .2 latent",
        final="64 A and 64 B rows. Score detached parameters at 0/6/12/18 after all training.",
        cost="Guarded train_epoch elapsed ns. Add one parameter-candidate evaluation per returned update to latent energy evaluations.",
        limits=asdict(LIMITS),
    )


def _check(d: CoupledInferenceDiagnostics, mode: str, cap: int) -> None:
    # A rejected proposal costs a step. Nonfinite candidates never enter the energy kernel.
    extra = int(d.used_fallback)
    if not (
        1 <= d.attempted_steps <= cap
        and d.attempted_steps == d.accepted_steps + extra
        and d.energy_evaluations == 1 + d.attempted_steps - int(d.reason == "nonfinite_candidate")
        and d.gradient_norm_evaluations == 1 + d.accepted_steps
        and d.energy_comparisons == d.accepted_steps + int(d.reason == "energy_increase")
        and all(isfinite(x) for x in (d.initial_energy, d.final_energy, d.final_gradient_inf_norm))
        and d.final_energy <= d.initial_energy
    ):
        raise ValueError("invalid inference work")
    if d.used_fallback:
        valid = d.reason in ("energy_increase", "numerical_failure", "nonfinite_candidate")
    elif d.reason == "max_steps":
        valid = d.accepted_steps == cap
    else:
        valid = (
            mode == "residual" and d.reason == "relative_energy_tolerance" and d.accepted_steps >= 2
        )
    if not valid:
        raise ValueError("invalid stopping reason")


def _train(
    row: dense.Row, initial: CoupledParameters, batches: tuple[AttributionBatch, ...], guard: Guard
) -> list[CoupledParameters]:
    cap, rule = policy(row["mode"])
    model = dense._new_model(row["method"], initial)
    if isinstance(model, MatchedBackpropNetwork):
        raise ValueError("unexpected training method")
    saved = [model.snapshot_parameters()]
    if dense._digest(saved[0]) != row["initial"]:
        raise ValueError("initialization mismatch")
    for batch in batches:
        guard()
        row["attempts"] += 1
        start = perf_counter_ns()
        try:
            result = model.train_epoch(
                batch.features, batch.targets, 0.03, cap, 0.2, inference_policy=rule
            )
        finally:
            row["training_ns"] += perf_counter_ns() - start
        row["returns"] += 1
        d = result.inference
        if d is None:
            raise ValueError("missing guarded diagnostics")
        row["updates"].append(asdict(d))
        _check(d, row["mode"], cap)
        params = model.snapshot_parameters()
        row["trajectory"].append(dense._digest(params))
        if row["returns"] % dense.PHASE == 0:
            saved.append(params)
    return saved


def _evaluate(report: dense.Row, guard: Guard) -> None:
    pending = []
    for i, (seed, train, final) in enumerate(SEEDS):
        batches, held = _validated_batches(
            *build_stream("recurring", training_rng=train, heldout_rng=final)
        )
        if (
            tuple(b.context for b in batches) != tuple("AAAAAABBBBBBAAAAAA")
            or any(b.role != "train" or b.features.shape != (8, 2) for b in batches)
            or [(b.context, b.features.shape) for b in held] != [("A", (64, 2)), ("B", (64, 2))]
        ):
            raise ValueError("unexpected stream")
        for batch in (*batches, *held):
            batch.features.flags.writeable = False
            batch.targets.flags.writeable = False
        initial = CoupledPredictiveCodingNetwork(2, dense.HIDDEN, seed).snapshot_parameters()
        for mode in MODES[i:] + MODES[:i]:
            reference = None
            for method in METHODS:
                row: dense.Row = dict(
                    seed=seed,
                    mode=mode,
                    method=method,
                    initial=dense._digest(initial),
                    attempts=0,
                    returns=0,
                    updates=[],
                    trajectory=[],
                    training_ns=0,
                    score_attempts=0,
                    score_returns=0,
                )
                report["runs"].append(row)
                saved = _train(row, initial, batches, guard)
                if method == "pc":
                    reference = row
                elif method == "neutral_cpc" and (
                    reference is None
                    or row["trajectory"] != reference["trajectory"]
                    or row["updates"] != reference["updates"]
                ):
                    raise ValueError("neutral parity failed")
                pending.append((row, saved, held))
    if sum(row["returns"] for row, _, _ in pending) != LIMITS.training_updates:
        raise ValueError("incomplete exposure")
    # Publish no metrics if even the last held-out endpoint fails.
    scores = []
    for row, states, held in pending:
        checkpoints = []
        for phase, params in zip((0, 6, 12, 18), states, strict=True):
            metrics: dense.Row = dict(after=phase)
            for batch in held:
                guard()
                row["score_attempts"] += 1
                predictions = predict_coupled(params, batch.features)
                row["score_returns"] += 1
                metrics[batch.context] = probability_scores(predictions, batch.targets)
            checkpoints.append(metrics)
        scores.append(checkpoints)
    guard()
    for (row, _, _), checkpoints in zip(pending, scores, strict=True):
        row["scores"] = checkpoints


def run() -> dense.Row:
    validate_local_pilot_request(PilotRequest(LIMITS))
    report: dense.Row = dict(protocol=describe(), status="incomplete", runs=[])
    start = perf_counter_ns()
    memory = ProcessRssSampler()

    def guard() -> None:
        if perf_counter_ns() - start >= LIMITS.wall_seconds * 1e9:
            raise TimeoutError("pilot clock expired")
        if (
            memory.sample() is None
            or memory.peak_bytes is None
            or memory.peak_bytes > LIMITS.process_memory_bytes
        ):
            raise MemoryError("pilot RSS unavailable or exceeded")

    try:
        with memory:
            guard()
            _evaluate(report, guard)
        guard()
        report["status"] = "complete"
    except Exception as exc:
        for row in report["runs"]:
            row.pop("scores", None)
        report["reason"] = f"{type(exc).__name__}: {exc}"[:512]
    report["elapsed_seconds"] = (perf_counter_ns() - start) / 1e9
    if memory.sample_count:
        report["process_rss"] = asdict(memory.snapshot())
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.describe:
        print(json.dumps(describe(), indent=2))
        return 0
    if any(
        os.environ.get(k) != "1"
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    ):
        parser.error("set BLAS, OMP and MKL thread limits to one before launch")
    with args.output.open("xb") as output:
        result = run()
        body = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
        if len(body) > LIMITS.storage_bytes:
            raise ValueError("report too large")
        output.write(body)
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
