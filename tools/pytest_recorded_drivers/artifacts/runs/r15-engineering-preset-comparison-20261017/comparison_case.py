"""Frozen engineering-preset comparison using the existing timed application.

Stage-only composition: no new production runner, control defaults or tuning.
"""

from dataclasses import asdict
import json
import os
import pickle
from time import perf_counter
from typing import Any

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

from src.adapters.coupled_inference_comparison import build_batches, _initial_record
from src.app.coupled_inference_summary import CASE_ORDER, summarize_inference_comparison
from src.app.timed_coupled_inference import run_timed_inference_case
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.coupled_inference import CoupledInferencePolicy
from src.core.coupled_predictive_coding import CoupledPredictiveCodingNetwork
from src.core.local_pilot_budget import PilotRequest, PilotResources, validate_local_pilot_request
from src.shared.process_memory import ProcessRssSampler

RESOURCES = PilotResources(
    wall_seconds=30, training_updates=480, environment_steps=0, replay_bytes=0
)


def describe_protocol() -> dict[str, Any]:
    return dict(
        protocol_id="coupled_engineering_preset_allocated_time_v1",
        classification="exploratory_fixed_data_allocated_wall_time_comparison",
        seeds=[23, 41, 59],
        case_order=[list(key) for key in CASE_ORDER],
        hidden_dims=[8, 8],
        learning_rate=0.03,
        precisions=[1.0, 1.0],
        inference_steps=6,
        inference_learning_rate=0.1,
        adaptive_policy=asdict(CoupledInferencePolicy(2, 1.0, None)),
        policy_origin="20261014 engineering example; not chosen from heldout scores",
        fixed_policy=None,
        training_rng=7421,
        heldout_rng=9221,
        training_rows=16,
        heldout_rows=128,
        target_rule="x0 + 0.25*x1 >= 0",
        training_seconds=0.01,
        maximum_window_seconds=1.1 * 0.01,
        max_updates_per_case=80,
        primary_metric="final_probability_bce_clip_1e-12_lower_better",
        secondary_metric="accuracy_threshold_ge_0.5_higher_better",
        difference_direction="adaptive_minus_fixed",
        score_release="after all training in each case; no feedback",
        timing_basis="whole train calls plus in-loop resource checks, bookkeeping and instrumentation",
        excluded_common_work="setup/copies/initial snapshot/deferred scoring; included in whole invocation",
        intervals="original nominal marginal95% t df2/4.303; no multiplicity claim",
        failure_policy="unscored failed cases retained, no retry/replacement/extension",
        limitations="n3 fixeddata; original10ms/10% overshoot; allocation is not equal CPUtime or exposure",
        resources=asdict(RESOURCES),
    )


def _run_case(
    row: dict[str, Any], initial: CoupledPredictiveCodingNetwork, budget: ToyBudgetSession
) -> None:
    started = perf_counter()
    before = None
    try:
        budget.before_final()
        before = pickle.dumps(initial.snapshot_state())
        training, heldout = build_batches()
        result = run_timed_inference_case(
            initial,
            training,
            heldout,
            training_seconds=0.01,
            max_updates=80,
            learning_rate=0.03,
            inference_steps=6,
            inference_learning_rate=0.1,
            policy=CoupledInferencePolicy(2, 1.0, None) if row["method"] == "adaptive" else None,
            budget=budget,
            clock=perf_counter,
        )
        row.update(status=result["status"], reason=result["reason"], result=result)
        budget.before_final()
    except Exception as error:
        row.update(status="failed", reason=f"{type(error).__name__}: {error}")
        if row["result"] is not None:
            row["result"].update(
                status="failed", reason=row["reason"], initial_scores=None, final_scores=None
            )
    finally:
        row["completed_updates"] = budget.updates_completed
        if before is not None:
            try:
                row["source_learner_unchanged"] = pickle.dumps(initial.snapshot_state()) == before
                if not row["source_learner_unchanged"]:
                    raise RuntimeError("timed application changed the original source learner")
            except Exception as error:
                row.update(status="failed", reason=f"{type(error).__name__}: {error}")
                if row["result"] is not None:
                    row["result"].update(
                        status="failed",
                        reason=row["reason"],
                        initial_scores=None,
                        final_scores=None,
                    )
        row["whole_case_seconds"] = perf_counter() - started


def run_comparison() -> dict[str, Any]:
    validate_local_pilot_request(PilotRequest(RESOURCES))
    started = perf_counter()
    deadline = started + RESOURCES.wall_seconds
    rows: list[dict[str, Any]] = [
        dict(
            seed=seed,
            method=method,
            status="not_run",
            reason="stopped before execution",
            result=None,
            whole_case_seconds=0.0,
            completed_updates=0,
            source_learner_unchanged=None,
        )
        for seed, method in CASE_ORDER
    ]
    errors: list[str] = []
    sources: dict[int, CoupledPredictiveCodingNetwork] = {}
    parameters: dict[str, Any] = {}
    sampler = None
    memory = None
    try:
        sampler = ProcessRssSampler()
        with sampler:
            # Why: sessions pay setup and earlier cases under the original
            # global deadline, never receiving fresh time at case admission.
            sessions = tuple(
                ToyBudgetSession(
                    ToyExecutionBudget(
                        max_training_updates=80,
                        max_wall_seconds=max(0.0, deadline - perf_counter()),
                        max_process_rss_bytes=RESOURCES.process_memory_bytes,
                    ),
                    perf_counter,
                )
                for _ in CASE_ORDER
            )
            for budget in sessions:
                budget.attach_memory(sampler)
                budget.before_final()
            for row, budget in zip(rows, sessions, strict=True):
                budget.before_final()
                seed = row["seed"]
                if seed not in sources:
                    sources[seed] = CoupledPredictiveCodingNetwork(
                        2, (8, 8), seed, precisions=(1.0, 1.0)
                    )
                    parameters[str(seed)] = _initial_record(sources[seed])
                _run_case(row, sources[seed], budget)
                if row["source_learner_unchanged"] is not True:
                    raise RuntimeError(
                        "source preservation unverified; refuse further case admission"
                    )
    except Exception as error:
        errors.append(f"{type(error).__name__}: {error}")
    try:
        summaries = summarize_inference_comparison(tuple(rows))
    except Exception as error:
        summaries = []
        errors.append(f"aggregation: {type(error).__name__}: {error}")
    if sampler is not None:
        try:
            memory = asdict(sampler.snapshot())
        except Exception as error:
            errors.append(f"{type(error).__name__}: {error}")
    elapsed = perf_counter() - started
    within = (
        elapsed <= RESOURCES.wall_seconds
        and memory is not None
        and memory["peak_bytes"] <= RESOURCES.process_memory_bytes
    )
    return dict(
        protocol=describe_protocol(),
        status="complete"
        if within and not errors and all(r["status"] == "complete" for r in rows)
        else "incomplete",
        runs=rows,
        summaries=summaries,
        global_errors=errors,
        initial_parameters=parameters,
        elapsed_seconds=elapsed,
        observed_process_rss=memory,
        within_resources=within,
        scientific_advantage_verified=False,
    )


def main() -> None:
    result = run_comparison()
    print(json.dumps(result, allow_nan=False, indent=2))
    if result["status"] != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
