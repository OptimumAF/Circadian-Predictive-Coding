"""Exercise paid native component-sleep rejection against a live stable actor."""

from dataclasses import asdict
from hashlib import sha256
import pickle
from time import perf_counter, perf_counter_ns
from typing import Any

import numpy as np

from src.adapters.numpy_learners import CircadianLearner
from src.app.actor_shadow import ActorShadowRuntime
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.circadian_predictive_coding import (
    CircadianConfig,
    CircadianNetworkSnapshot,
    CircadianPredictiveCodingNetwork,
)
from src.core.actor_ports import ConsolidatedState
from src.core.experience import Experience, ExperiencePermissions, LabelArrival, LogicalClock
from src.shared.process_memory import ProcessRssSampler

SLEEP_REQUESTS = 64
SLEEP_QUOTA = 2
MAX_SECONDS = 20
MAX_RSS = 256 * 1024**2


class _ProposalBudgetRefused(ValueError):
    """The injected proposal budget has rejected a completed native preparation."""


def _trusted_bytes(value: object) -> bytes:
    # These are local owned model snapshots, never data loaded from a caller.
    return pickle.dumps(value, protocol=5)


def run_sleep_rejection_soak(seed: int = 23) -> dict[str, Any]:
    if type(seed) is not int or seed != 23:
        raise ValueError("sleep-rejection-soak uses the fixed seed 23")
    started = perf_counter()
    memory = ProcessRssSampler(interval_seconds=0.01)
    wake_receipts: list[dict[str, Any]] = []
    sleep_requests: list[dict[str, Any]] = []
    preparations: list[dict[str, Any]] = []
    reads: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "scenario": "sleep-rejection-soak",
        "complete": False,
        "reason": None,
        "protocol": {
            "seed": seed,
            "native_shape": [2, 4, 1],
            "label_delay": 2,
            "consolidation_attempt_limit": SLEEP_QUOTA,
            "sleep_requests": SLEEP_REQUESTS,
            "max_proposal_bytes": 0,
            "fault": "explicit zero proposal payload budget after native preparation",
            "max_app_seconds": MAX_SECONDS,
            "max_rss_bytes": MAX_RSS,
        },
        "wake_receipts": wake_receipts,
        "sleep_requests": sleep_requests,
        "native_preparations": preparations,
        "serving_reads": reads,
    }
    budget = ToyBudgetSession(
        ToyExecutionBudget(
            max_training_updates=2, max_wall_seconds=MAX_SECONDS, max_process_rss_bytes=MAX_RSS
        ),
        perf_counter,
    )
    try:
        with memory:
            budget.attach_memory(memory)
            budget.before_final()
            source = CircadianLearner(
                CircadianPredictiveCodingNetwork(
                    2,
                    4,
                    seed=seed,
                    min_hidden_dim=4,
                    max_hidden_dim=4,
                    circadian_config=CircadianConfig(
                        sleep_mode="components",
                        sleep_enable_split=False,
                        sleep_enable_prune=False,
                        sleep_enable_replay=False,
                        sleep_enable_homeostasis=True,
                        homeostatic_downscale_factor=0.8,
                    ),
                ),
                learning_rate=0.03,
                inference_steps=2,
                inference_learning_rate=0.2,
            )
            initial_source = _trusted_bytes(source.snapshot_state())
            clock = LogicalClock()
            runtime = ActorShadowRuntime(
                source,
                actor_version="actor-0",
                candidate_version="candidate-0",
                clock=clock,
                budget=budget,
                max_experiences=2,
                max_consolidations=SLEEP_QUOTA,
            )
            initial_actor = _trusted_bytes(runtime.actor.snapshot_state())
            first_prediction: np.ndarray[Any, Any] | None = None

            def wake(
                sample: str, tick: int, features: list[list[float]], labels: list[list[float]]
            ) -> None:
                clock.advance_to(tick)
                runtime.record_experience(
                    Experience(
                        sample,
                        "train",
                        tick,
                        "actor-0",
                        np.array(features),
                        "train",
                        ExperiencePermissions(training=True),
                    )
                )
                if runtime.train_ready():
                    raise ValueError("wake processed data before the labels arrived")
                clock.advance_to(tick + 2)
                runtime.record_label(
                    LabelArrival(
                        f"{sample}-labels",
                        sample,
                        "train",
                        tick + 2,
                        "actor-0",
                        np.array(labels),
                    )
                )
                receipts = runtime.train_ready()
                wake_receipts.extend(asdict(receipt) for receipt in receipts)
                if len(receipts) != 1 or receipts[0].applied_at != tick + 2:
                    raise ValueError("wake did not apply one arrived batch at the fixed tick")

            def serve() -> None:
                nonlocal first_prediction
                began = perf_counter_ns()
                result = runtime.actor.predict(np.array([[0.3, -0.2]]))
                reads.append(
                    {
                        "version": result.actor_version,
                        "elapsed_ns": perf_counter_ns() - began,
                        "probability": float(result.prediction[0, 0]),
                    }
                )
                if first_prediction is None:
                    first_prediction = result.prediction
                if (
                    result.actor_version != "actor-0"
                    or not np.isfinite(result.prediction).all()
                    or not np.array_equal(result.prediction, first_prediction)
                ):
                    raise ValueError("stable actor changed across rejected sleep")

            def prepare(
                state: CircadianNetworkSnapshot,
            ) -> ConsolidatedState[CircadianNetworkSnapshot]:
                row: dict[str, Any] = {"completed": False}
                preparations.append(row)
                result = source.prepare_component_sleep(state)
                payload = _trusted_bytes(result.state)
                row.update(
                    completed=True,
                    diagnostic=asdict(result.diagnostic),
                    bytes=len(payload),
                    changed=payload != _trusted_bytes(state),
                )
                if len(payload) > 0:
                    raise _ProposalBudgetRefused("zero native proposal byte budget")
                return result

            wake("before-sleep", 0, [[0.3, -0.2], [-0.5, 0.4]], [[1.0], [0.0]])
            candidate = _trusted_bytes(runtime.candidate_snapshot().state)
            for index in range(SLEEP_REQUESTS):
                budget.before_final()
                event = f"sleep-{index}"
                row = {"event": event, "outcome": "incomplete"}
                sleep_requests.append(row)
                calls_before = len(preparations)
                try:
                    runtime.consolidate(event, prepare)
                except _ProposalBudgetRefused:
                    row["outcome"] = "prepared_then_refused"
                    if index >= SLEEP_QUOTA or len(preparations) != calls_before + 1:
                        raise ValueError(
                            "native proposal paid attempts exceeded the declared quota"
                        )
                except ValueError as error:
                    if str(error) != "consolidation attempt quota exhausted" or index < SLEEP_QUOTA:
                        raise
                    if len(preparations) != calls_before:
                        raise ValueError(
                            "quota-refused proposal reached native preparation"
                        ) from error
                    row["outcome"] = "attempt_quota"
                else:
                    raise ValueError("injected zero-byte guard allowed a consolidation")
                if _trusted_bytes(runtime.candidate_snapshot().state) != candidate:
                    raise ValueError("rejected sleep changed the trained candidate")
                serve()
            wake("after-sleep", 3, [[0.4, -0.1], [-0.6, 0.2]], [[1.0], [0.0]])
            serve()
            candidate_after = _trusted_bytes(runtime.candidate_snapshot().state)
            report.update(
                candidate_after_first_wake_sha256=sha256(candidate).hexdigest(),
                candidate_after_second_wake_sha256=sha256(candidate_after).hexdigest(),
                source_unchanged=_trusted_bytes(source.snapshot_state()) == initial_source,
                actor_unchanged=_trusted_bytes(runtime.actor.snapshot_state()) == initial_actor,
                committed_sleeps=len(runtime.applied_consolidations),
                training_rows=4,
            )
            if (
                candidate_after == candidate
                or not all(row["completed"] and row["changed"] for row in preparations)
                or len(preparations) != SLEEP_QUOTA
                or len(reads) != SLEEP_REQUESTS + 1
                or report["committed_sleeps"]
                or not report["source_unchanged"]
                or not report["actor_unchanged"]
                or budget.updates_completed != 2
            ):
                raise ValueError(
                    "sleep rejection soak departed from the fixed state or work contract"
                )
            budget.before_final()
            report["complete"] = True
    except Exception as error:
        report.update(complete=False, reason=f"{type(error).__name__}: {error}"[:512])
    report["charged_wakes"] = budget.updates_completed
    report["process_rss"] = asdict(memory.snapshot()) if memory.peak_bytes is not None else None
    report["elapsed_seconds"] = perf_counter() - started
    if report["complete"] and (
        report["elapsed_seconds"] >= MAX_SECONDS
        or memory.peak_bytes is None
        or memory.peak_bytes > MAX_RSS
    ):
        report.update(complete=False, reason="sleep rejection terminal resource limit exceeded")
    return report
