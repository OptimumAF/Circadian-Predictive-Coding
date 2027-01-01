"""P2.6a fixed A/B/A pilot with matched dense matrix work at phase boundaries."""

import argparse
from collections.abc import Callable
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic
from typing import Any

from src.adapters.coupled_attribution_pilot import build_stream
from src.app.coupled_attribution import AttributionBatch, _validated_batches
from src.core.binary_probability_scores import probability_scores
from src.core.coupled_circadian_predictive_coding import (
    CoupledCircadianConfig,
    CoupledCircadianPredictiveCodingNetwork,
)
from src.core.coupled_energy import CoupledParameters, predict_coupled
from src.core.coupled_predictive_coding import CoupledPredictiveCodingNetwork
from src.core.local_pilot_budget import PilotRequest, PilotResources, validate_local_pilot_request
from src.core.matched_backprop import MatchedBackpropNetwork
from src.shared.process_memory import ProcessRssSampler

Row = dict[str, Any]
Model = CoupledPredictiveCodingNetwork | MatchedBackpropNetwork
SEEDS = (101, 103, 107)
ARMS = ("bp", "bp_work", "pc", "neutral_cpc", "gated_cpc")
HIDDEN = (12, 8)
PHASE = 6
BATCH = 8
INFERENCE = 4
TRAIN, FINAL = 268501, 268502
LIMITS = PilotResources(training_updates=387, environment_steps=0, replay_bytes=0)


def schedule(arm: str) -> tuple[int, ...]:
    """Allocate one extra BP step on the final arrival in each six-batch phase."""
    if arm not in ARMS:
        raise ValueError("unknown arm")
    return (3, 3, 3, 3, 3, 4) if arm == "bp_work" else (1,) * PHASE


def work(arm: str, updates: int) -> Row:
    """Count each product by shape. No input gradient is computed by either kernel."""
    first, second = HIDDEN
    latent_init = 2 * first + first * second
    forward = latent_init + second
    propagated = second + first * second
    evaluation = 2 * forward + propagated
    bp = arm in ("bp", "bp_work")
    steps = 0 if bp else INFERENCE
    calls = updates * (2 + steps)
    return dict(
        updates=updates,
        rows=updates * BATCH,
        evaluations=calls,
        latent_steps=steps * updates,
        dense_macs=BATCH * (evaluation * calls + (0 if bp else latent_init * updates)),
    )


def describe() -> Row:
    phase = {arm: work(arm, sum(schedule(arm))) for arm in ARMS}
    if len({row["dense_macs"] for arm, row in phase.items() if arm != "bp"}) != 1:
        raise ValueError("unmatched phase work")
    if len(SEEDS) * 3 * sum(row["updates"] for row in phase.values()) != LIMITS.training_updates:
        raise ValueError("wrong pilot budget")
    return dict(
        study="P2.6a-685",
        seeds=SEEDS,
        training_rng=TRAIN,
        heldout_rng=FINAL,
        data="recurring A/B/A, six batches of eight per phase, immediate labels",
        topology=(2, *HIDDEN, 1),
        learning_rate=0.03,
        inference_steps=INFERENCE,
        inference_rate=0.2,
        precisions=(1.0, 1.0),
        neutral=asdict(CoupledCircadianConfig.matched_pc_control()),
        gated=asdict(CoupledCircadianConfig()),
        schedule={arm: schedule(arm) for arm in ARMS},
        phase_work=phase,
        work_scope="Dense training MACs only. Excludes scoring, elementwise work, copies and chemistry.",
        metrics="BCE and accuracy, 64 fresh rows per context, after training all arms",
        limits=asdict(LIMITS),
    )


def _new_model(arm: str, initial: CoupledParameters) -> Model:
    if arm in ("bp", "bp_work"):
        return MatchedBackpropNetwork(initial)
    model: CoupledPredictiveCodingNetwork
    if arm == "pc":
        model = CoupledPredictiveCodingNetwork(2, HIDDEN, 0)
    elif arm in ("neutral_cpc", "gated_cpc"):
        config = (
            CoupledCircadianConfig.matched_pc_control()
            if arm == "neutral_cpc"
            else CoupledCircadianConfig()
        )
        model = CoupledCircadianPredictiveCodingNetwork(2, HIDDEN, 0, config=config)
    else:
        raise ValueError("unknown arm")
    model.restore_parameters(initial)
    return model


def _digest(p: CoupledParameters) -> str:
    digest = sha256()
    for a in (*p.hidden_weights, *p.hidden_biases, p.output_weight, p.output_bias):
        digest.update(a.tobytes())
    return digest.hexdigest()


def _train(
    row: Row,
    initial: CoupledParameters,
    batches: tuple[AttributionBatch, ...],
    guard: Callable[[], None],
) -> list[CoupledParameters]:
    arm = row["arm"]
    repeats = schedule(arm)
    if len(batches) != 18 or any(
        b.role != "train" or b.features.shape != (BATCH, 2) for b in batches
    ):
        raise ValueError("unexpected training partition")
    model = _new_model(arm, initial)
    saved = [model.snapshot_parameters()]
    if _digest(saved[0]) != _digest(initial):
        raise ValueError("initialization mismatch")
    row["trajectory"] = [_digest(initial)]
    row["checkpoints"] = [work(arm, 0)]
    for index, batch in enumerate(batches):
        for _ in range(repeats[index % PHASE]):
            guard()
            row["attempted"] += 1
            if isinstance(model, MatchedBackpropNetwork):
                model.train_epoch(batch.features, batch.targets, 0.03)
            else:
                model.train_epoch(batch.features, batch.targets, 0.03, INFERENCE, 0.2)
            row["completed"] += 1
            params = model.snapshot_parameters()
            row["trajectory"].append(_digest(params))
        if (index + 1) % PHASE == 0:
            saved.append(params)
            row["checkpoints"].append(work(arm, row["completed"]))
    return saved


def _evaluate(rows: list[Row], guard: Callable[[], None]) -> None:
    batches, heldout = _validated_batches(
        *build_stream("recurring", training_rng=TRAIN, heldout_rng=FINAL)
    )
    if tuple(b.context for b in batches) != tuple("AAAAAABBBBBBAAAAAA") or tuple(
        (b.context, b.features.shape) for b in heldout
    ) != (("A", (64, 2)), ("B", (64, 2))):
        raise ValueError("unexpected data schedule")
    for batch in (*batches, *heldout):
        batch.features.flags.writeable = False
        batch.targets.flags.writeable = False
    checkpoints = []
    for seed in SEEDS:
        initial = CoupledPredictiveCodingNetwork(2, HIDDEN, seed).snapshot_parameters()
        arms = {r["arm"]: r for r in rows if r["seed"] == seed}
        for arm in ARMS:
            row = arms[arm]
            row["status"] = "training"
            started = monotonic()
            try:
                checkpoints.append(_train(row, initial, batches, guard))
            finally:
                row["training_seconds"] = monotonic() - started
                row["work"] = work(arm, row["completed"])
            row["status"] = "trained"
        if arms["pc"]["trajectory"] != arms["neutral_cpc"]["trajectory"]:
            raise ValueError("neutral parity failed")
    if sum(r["completed"] for r in rows) != LIMITS.training_updates:
        raise ValueError("incomplete training")
    # No final features reach a training model. Score only detached parameters.
    for row, states in zip(rows, checkpoints, strict=True):
        row["status"] = "scoring"
        for ledger, params in zip(row["checkpoints"], states, strict=True):
            ledger["scores"] = {}
            for batch in heldout:
                guard()
                row["score_attempts"] += 1
                predictions = predict_coupled(params, batch.features)
                row["score_returns"] += 1
                ledger["scores"][batch.context] = probability_scores(predictions, batch.targets)
        row["status"] = "complete"


def run() -> Row:
    validate_local_pilot_request(PilotRequest(LIMITS))
    rows: list[Row] = [
        dict(
            seed=s,
            arm=a,
            status="not_run",
            attempted=0,
            completed=0,
            score_attempts=0,
            score_returns=0,
        )
        for s in SEEDS
        for a in ARMS
    ]
    result: Row = dict(protocol=describe(), status="incomplete", runs=rows)
    clock = monotonic()
    sampler = ProcessRssSampler()

    def guard() -> None:
        if monotonic() - clock > LIMITS.wall_seconds:
            raise TimeoutError("pilot clock expired")
        if sampler.snapshot().peak_bytes > LIMITS.process_memory_bytes:
            raise MemoryError("pilot RSS exceeded")

    try:
        with sampler:
            guard()
            _evaluate(rows, guard)
            sampler.sample()
        guard()
        result["status"] = "complete"
    except Exception as exc:
        # A late resource refusal invalidates the whole comparison, even after scoring.
        for row in rows:
            for checkpoint in row.get("checkpoints", ()):
                checkpoint.pop("scores", None)
        result["reason"] = f"{type(exc).__name__}: {exc}"[:512]
    result["elapsed_seconds"] = monotonic() - clock
    if sampler.sample_count:
        result["process_rss"] = asdict(sampler.snapshot())
    return result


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
        report = run()
        body = json.dumps(report, allow_nan=False).encode()
        if len(body) > LIMITS.storage_bytes:
            raise ValueError("report exceeds pilot storage")
        output.write(body)
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
