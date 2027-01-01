"""Observe local guard refusal on one update or a bounded TRAIN stream.

Input: an explicit seed. Output: JSON observations from real native/serving ports.
A zero serialized-state budget deliberately exercises rejection. No final data,
training comparison, checkpoint decoding, policy tuning or promotion is performed.
"""

from dataclasses import asdict
from hashlib import sha256
import pickle
from time import perf_counter, perf_counter_ns
from typing import Any

import numpy as np

from src.adapters.numpy_learners import Array, BackpropLearner, BackpropSnapshot
from src.app.actor_shadow import ActorShadowRuntime
from src.app.promotion_guard_evaluation import (
    GuardEvaluationObservation,
    PromotionGuardEvaluator,
    require_guard_observation,
)
from src.app.serving_promotion import PromotableActor, PromotionRejected, ServingPromotionController
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.experience import Experience, ExperiencePermissions, LabelArrival, LogicalClock
from src.core.backprop_mlp import BackpropMLP
from src.core.promotion_guard import GuardBatch, PromotionPolicy
from src.core.serving_ports import ServingConfiguration
from src.shared.process_memory import ProcessRssSampler


def _serialized(value: object) -> bytes:
    # Trusted in-memory state only. This example never unpickles external data.
    return pickle.dumps(value, protocol=5)


def _digest(value: object) -> str:
    return sha256(_serialized(value)).hexdigest()


def _controller(
    actor: PromotableActor[Array, Array, Array, BackpropSnapshot],
    source: BackpropLearner,
    *,
    policy_override: PromotionPolicy | None = None,
    observation: GuardEvaluationObservation | None = None,
) -> ServingPromotionController[Array, Array, Array, BackpropSnapshot]:
    def build(_state: BackpropSnapshot) -> BackpropLearner:
        return source.fork()

    def state_valid(state: BackpropSnapshot) -> bool:
        try:
            source.fork().restore_state(state)
        except ValueError:
            return False
        return True

    evaluator = PromotionGuardEvaluator(
        build_learner=build,
        utility=lambda prediction, target: float(1 - np.mean((prediction - target) ** 2)),
        actions=lambda prediction: tuple("1" if p >= 0.5 else "0" for p in prediction[:, 0]),
        state_valid=state_valid,
        prediction_valid=lambda prediction: bool(np.isfinite(prediction).all()),
        resource_bytes=lambda state: len(_serialized(state)),
        state_digest=_digest,
        clock=perf_counter,
        observation=observation,
    )
    # Why: zero bytes is an explicit fault injection, fixed before any run. Other
    # bounds allow all valid binary probabilities; no threshold is fitted to data.
    policy = policy_override or PromotionPolicy(
        "binary_one_minus_brier_v1",
        "trusted_local_pickle_bytes_v1",
        0.0,
        -1.0,
        1.0,
        60.0,
        0,
        ("0", "1"),
    )
    return ServingPromotionController(
        actor,
        policy=policy,
        evaluator=evaluator,
        build_learner=build,
        state_digest=_digest,
    )


def run_rejection_demo(
    seed: int = 23, *, observation: GuardEvaluationObservation | None = None
) -> dict[str, object]:
    """Optionally observe the guard separately from the original rejection report."""
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer between 0 and 4294967295")
    require_guard_observation(observation)
    source = BackpropLearner(BackpropMLP(2, 4, seed=seed), learning_rate=0.03)
    actor = PromotableActor(
        source,
        version="actor-0",
        configuration=ServingConfiguration(3, 2),
        feature_digest=_digest,
        metadata={"route": "original"},
    )
    clock = LogicalClock()
    runtime = ActorShadowRuntime(
        source,
        actor_version="actor-0",
        candidate_version="candidate-0",
        clock=clock,
        budget=ToyBudgetSession(ToyExecutionBudget(max_training_updates=1), perf_counter),
        max_experiences=1,
        max_consolidations=0,
        actor=actor,
    )
    features = np.array([[0.3, -0.2]])
    runtime.record_experience(
        Experience(
            "s0",
            "train",
            0,
            "actor-0",
            features,
            "train",
            ExperiencePermissions(training=True),
        )
    )
    runtime.record_label(LabelArrival("label-0", "s0", "train", 2, "actor-0", np.array([[1.0]])))
    clock.advance_to(2)
    runtime.train_ready()
    served_before = actor.serve(features, now=2)
    before = actor.serving_snapshot()
    controller = _controller(actor, source, observation=observation)
    new = GuardBatch(
        "new", (("guard-new", "g0"),), 2, np.array([[0.7, -0.4]]), np.array([[1.0]]), "inner_guard"
    )
    old = GuardBatch(
        "old", (("guard-old", "g0"),), 2, np.array([[-0.6, 0.5]]), np.array([[0.0]]), "inner_guard"
    )
    try:
        controller.prepare(runtime, new, old, now=2, training_ids=frozenset({("train", "s0")}))
    except PromotionRejected as error:
        report = error.report
    else:
        raise RuntimeError("zero-resource fault injection unexpectedly accepted a candidate")
    after = actor.serving_snapshot()
    served_after = actor.serve(features, now=2)
    return {
        "schema_version": 1,
        "protocol_id": "native_promotion_rejection_v1",
        "scope": "integration_fault_injection",
        "seed": seed,
        "method": "backprop",
        "completed_updates": runtime.candidate_snapshot().wake_updates,
        "guard_roles": [new.role, old.role],
        "guard_report": asdict(report),
        "serving_unchanged": _serialized(before) == _serialized(after),
        "actor_version_before": served_before.actor_version,
        "actor_version_after": served_after.actor_version,
        "actor_predictions_before": served_before.prediction.tolist(),
        "actor_predictions_after": served_after.prediction.tolist(),
        "cache_hit_after": served_after.cache_hit,
    }


SOAK_PHASES = ("A", "B", "A-return")
SOAK_PHASE_UPDATES = 24
SOAK_CACHE = ServingConfiguration(cache_ttl_ticks=3, max_cache_entries=2)
SOAK_WALL_SECONDS = 20
SOAK_RSS_BYTES = 256 * 1024**2
SOAK_THRESHOLD = 0.5


def _class_targets(features: Array, phase: str) -> Array:
    labels = (features[:, :1] > 0.0).astype(np.float64)
    return 1.0 - labels if phase == "B" else labels


def _score(probabilities: Array, labels: Array) -> dict[str, float]:
    return dict(
        accuracy=float(np.mean((probabilities >= SOAK_THRESHOLD) == labels)),
        brier=float(np.mean((probabilities - labels) ** 2)),
    )


def _safe_serving_call(actor, features, now, original_digest, records):
    started = perf_counter_ns()
    row: dict[str, Any] = dict(now=now, returned=False)
    records.append(row)
    result = actor.serve(features, now=now)
    row.update(
        returned=True,
        elapsed_ns=perf_counter_ns() - started,
        cache_hit=result.cache_hit,
        generation=result.generation,
        version=result.actor_version,
        prediction=result.prediction.tolist(),
    )
    snapshot = actor.serving_snapshot()
    row["cache_entries"] = len(snapshot.cache)
    if (
        result.generation != 0
        or result.actor_version != "actor-0"
        or _digest(snapshot.model_state) != original_digest
        or not np.isfinite(result.prediction).all()
        or len(snapshot.cache) > SOAK_CACHE.max_cache_entries
    ):
        raise ValueError("serving changed or exceeded its declared cache capacity during the soak")
    return result.prediction


def run_rejection_soak(seed: int = 23) -> dict[str, Any]:
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer between 0 and 4294967295")
    total_updates = len(SOAK_PHASES) * SOAK_PHASE_UPDATES
    budget = ToyBudgetSession(
        ToyExecutionBudget(
            max_training_updates=total_updates,
            max_wall_seconds=SOAK_WALL_SECONDS,
            max_process_rss_bytes=SOAK_RSS_BYTES,
        ),
        perf_counter,
    )
    report: dict[str, Any] = dict(
        protocol_id="native_repeated_promotion_rejection_v1",
        seed=seed,
        complete=False,
        error=None,
        phases=SOAK_PHASES,
        phase_updates=SOAK_PHASE_UPDATES,
        budget_limits=asdict(budget.budget),
        cache_configuration=asdict(SOAK_CACHE),
        trials=[],
        phase_scores=[],
        completed_updates=0,
        replay_rows=0,
        process_rss=None,
    )
    with ProcessRssSampler() as rss:
        try:
            budget.attach_memory(rss)
            source = BackpropLearner(BackpropMLP(2, 4, seed=seed), learning_rate=0.12)
            actor = PromotableActor(
                source,
                version="actor-0",
                configuration=SOAK_CACHE,
                feature_digest=_digest,
                metadata={"route": "original"},
            )
            original = actor.serving_snapshot()
            original_digest = _digest(original.model_state)
            source_digest = _digest(source.snapshot_state())
            clock = LogicalClock()
            runtime = ActorShadowRuntime(
                source,
                actor_version="actor-0",
                candidate_version="candidate-0",
                clock=clock,
                budget=budget,
                max_experiences=total_updates,
                max_consolidations=0,
                actor=actor,
            )
            controller = _controller(actor, source)
            reader = source.fork()
            new = GuardBatch(
                "new",
                (("guard-new", "positive"),),
                0,
                np.array([[0.36, -0.41]]),
                np.array([[1.0]]),
                "inner_guard",
            )
            old = GuardBatch(
                "old",
                (("guard-old", "negative"),),
                0,
                np.array([[-0.57, 0.55]]),
                np.array([[0.0]]),
                "inner_guard",
            )
            development = np.array([[-0.88, -0.53], [-0.33, 0.31], [0.28, -0.19], [0.93, 0.68]])
            for phase in SOAK_PHASES:
                for step in range(SOAK_PHASE_UPDATES):
                    index = len(report["trials"])
                    observed_at, arrived_at = 2 * index, 2 * index + 1
                    trial: dict[str, Any] = dict(
                        phase=phase,
                        step=step,
                        observation_tick=observed_at,
                        label_tick=arrived_at,
                        train_attempted_rows=0,
                        train_returned_rows=0,
                        guard_attempted=False,
                        guard_refusal=None,
                        serve=[],
                    )
                    report["trials"].append(trial)
                    # Three recurring requests exercise cache hits and eviction with capacity two.
                    query = np.array([[0.62, (index % 3 - 1) * 0.5]])
                    _safe_serving_call(actor, query, observed_at, original_digest, trial["serve"])
                    magnitude = 0.45 + 0.05 * (step % 5)
                    secondary = 0.13 * (step % 7 - 3)
                    features = np.array([[-magnitude, secondary], [magnitude, -secondary]])
                    sample = f"batch-{index}"
                    clock.advance_to(observed_at)
                    runtime.record_experience(
                        Experience(
                            sample,
                            "soak-train",
                            observed_at,
                            "actor-0",
                            features,
                            "train",
                            ExperiencePermissions(training=True),
                        )
                    )
                    clock.advance_to(arrived_at)
                    runtime.record_label(
                        LabelArrival(
                            f"label-{index}",
                            sample,
                            "soak-train",
                            arrived_at,
                            "actor-0",
                            _class_targets(features, phase),
                        )
                    )
                    trial["train_attempted_rows"] = len(features)
                    updated = runtime.train_ready(max_updates=1)
                    if len(updated) != 1 or updated[0].sample_id != sample:
                        raise ValueError(
                            "delayed TRAIN did not apply the originally arrived sample"
                        )
                    trial["train_returned_rows"] = len(features)
                    before = actor.serving_snapshot()
                    trial["guard_attempted"] = True
                    try:
                        controller.prepare(
                            runtime, new, old, now=arrived_at, training_ids=frozenset()
                        )
                    except PromotionRejected as rejection:
                        trial["guard_refusal"] = dict(
                            reasons=rejection.report.decision.reasons,
                            evidence=asdict(rejection.report.evidence),
                            wake_updates=rejection.report.candidate_revision[0],
                        )
                        if rejection.report.decision.reasons != ("resource",):
                            raise ValueError(
                                "the guard refused for a reason other than the fixed resource fault"
                            )
                    else:
                        raise ValueError("zero resource budget unexpectedly accepted a candidate")
                    trial["guard_preserved_serving"] = _digest(before) == _digest(
                        actor.serving_snapshot()
                    )
                    if not trial["guard_preserved_serving"]:
                        raise ValueError(
                            "guard refusal changed the original serving snapshot or cache"
                        )
                    _safe_serving_call(actor, query, arrived_at, original_digest, trial["serve"])
                    if (
                        trial["serve"][0]["prediction"] != trial["serve"][1]["prediction"]
                        or not trial["serve"][1]["cache_hit"]
                    ):
                        raise ValueError(
                            "post-refusal serving did not return the original cached prediction"
                        )
                budget.before_final()
                snapshot = runtime.candidate_snapshot()
                score: dict[str, Any] = dict(
                    phase=phase,
                    rows=len(development),
                    serving=[],
                    predictions={},
                    private_forecast_attempted=False,
                )
                report["phase_scores"].append(score)
                deployed = _safe_serving_call(
                    actor, development, arrived_at, original_digest, score["serving"]
                )
                reader.restore_state(snapshot.state)
                score["private_forecast_attempted"] = True
                candidate = reader.predict(development)
                for name, probabilities in (
                    ("deployed", deployed),
                    ("private_candidate", candidate),
                ):
                    score["predictions"][name] = dict(
                        values=probabilities.tolist(),
                        A=_score(probabilities, _class_targets(development, "A")),
                        B=_score(probabilities, _class_targets(development, "B")),
                    )
            if _digest(source.snapshot_state()) != source_digest:
                raise ValueError("private learning changed the original source")
            if len(runtime.applied_updates) != total_updates:
                raise ValueError("soak did not return every planned TRAIN receipt")
            budget.before_final()
            budget.complete_memory()
            report["complete"] = True
        except (RuntimeError, ValueError, FloatingPointError) as error:
            report["error"] = f"{type(error).__name__}: {error}"
        finally:
            budget.record_memory_snapshot()
            report["completed_updates"] = budget.updates_completed
            report["replay_rows"] = budget.replay_examples_completed
            segment = budget.process_rss_segment
            report["process_rss"] = None if segment is None else asdict(segment)
    requests = [call for row in report["trials"] for call in row["serve"]]
    returned = [call for call in requests if call["returned"]]
    report["regular_requests"] = dict(attempted=len(requests), returned=len(returned))
    for name, group in (
        ("cache_hit", [call for call in returned if call["cache_hit"]]),
        ("cache_miss", [call for call in returned if not call["cache_hit"]]),
    ):
        times = [call["elapsed_ns"] for call in group]
        report.setdefault("request_latency", {})[name] = dict(
            returns=len(times),
            p50_ns=None if not times else float(np.percentile(times, 50)),
            p95_ns=None if not times else float(np.percentile(times, 95)),
        )
    return report
