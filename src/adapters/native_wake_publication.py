"""Exercise two ordinary guarded native wakes with lifetime action ownership."""

from dataclasses import asdict
from time import perf_counter, perf_counter_ns
from typing import Any

import numpy as np

from src.adapters.numpy_learners import BackpropLearner
from src.adapters.promotion_rejection_demo import _controller, _digest
from src.app.actor_shadow import ActorShadowRuntime
from src.app.resource_sharing import ResourceSharedRuntime, ServingPriorityGate
from src.app.serving_promotion import PromotableActor, PromotionRejected
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.adaptation_action import AdaptationAction, AdaptationEnvelope
from src.core.backprop_mlp import BackpropMLP
from src.core.experience import Experience, ExperiencePermissions, LabelArrival, LogicalClock
from src.core.promotion_guard import GuardBatch, PromotionPolicy
from src.core.resource_sharing import SharingLimits
from src.core.serving_ports import ServingConfiguration
from src.shared.process_memory import ProcessRssSampler

TRAIN = ((-0.9, -0.5, 0.5, 0.9), (-0.85, -0.45, 0.45, 0.85))
VERSION = ("actor-initial", "actor-a", "actor-b")
POLICY = PromotionPolicy(
    "binary_one_minus_brier_v1",
    "trusted_local_pickle_bytes_v1",
    0.5,
    0.0,
    0.0,
    0.060,
    64 * 1024,
    ("0", "1"),
)


def _features(coordinates, second=0.0):
    return np.array([(value, second) for value in coordinates], dtype=np.float64)


def _targets(features):
    return (features[:, :1] > 0).astype(np.float64)


def _source() -> BackpropLearner:
    model = BackpropMLP(2, 4, seed=23)
    model.weight_input_hidden[:] = [[1, -1, 0, 0], [0, 0, 0, 0]]
    model.weight_hidden_output.fill(0)
    return BackpropLearner(model, learning_rate=0.15)


def _observation(index, clock, actor_version, *, sample=None):
    return Experience(
        f"sample-{index}" if sample is None else sample,
        "native-wake-train",
        clock.now(),
        actor_version,
        _features(TRAIN[index]),
        "train",
        ExperiencePermissions(training=True),
    )


def _guard(name, index, now, coordinates, second):
    features = _features(coordinates, second)
    return GuardBatch(
        name,
        tuple((f"guard-{index}-{name}", f"row-{row}") for row in range(len(features))),
        now,
        features,
        _targets(features),
        "inner_guard",
    )


def run_wake_publications(seed: int = 23) -> dict[str, Any]:
    if type(seed) is not int or seed != 23:
        raise ValueError("native wake publication uses the fixed seed 23")
    report: dict[str, Any] = dict(
        protocol_id="native_finite_wake_publication_v1",
        complete=False,
        error=None,
        seed=seed,
        phases=[],
        serving=[],
        stale_observation=None,
        source_unchanged=None,
        old_cursor_unchanged=None,
    )
    budget = ToyBudgetSession(
        ToyExecutionBudget(
            max_training_updates=2,
            max_wall_seconds=20,
            max_process_rss_bytes=256 * 1024**2,
        ),
        perf_counter,
    )
    shared = None
    gate = None
    with ProcessRssSampler() as sampler:
        try:
            budget.attach_memory(sampler)
            budget.before_final()
            source = _source()
            source_digest = _digest(source.snapshot_state())
            actor = PromotableActor(
                source,
                version=VERSION[0],
                configuration=ServingConfiguration(4, 2),
                feature_digest=_digest,
                metadata={"scope": "native_finite_wake"},
            )
            clock = LogicalClock()
            original = ActorShadowRuntime(
                source,
                actor_version=VERSION[0],
                candidate_version=VERSION[1],
                clock=clock,
                budget=budget,
                max_experiences=2,
                max_consolidations=0,
                actor=actor,
            )
            runtime = original
            gate = ServingPriorityGate(SharingLimits(1, 2, 1), resource_available=lambda: True)
            envelope = AdaptationEnvelope(
                (AdaptationAction("wait"), AdaptationAction("wake", 1)), 6, 2
            )
            shared = ResourceSharedRuntime(runtime, gate, action_envelope=envelope)
            controller = _controller(actor, source, policy_override=POLICY)
            query = _features((-0.6, 0.6), 0.15)

            def serve(label: str, generation: int, shared=shared) -> None:
                row: dict[str, Any] = dict(label=label, returned=False, generation=generation)
                report["serving"].append(row)
                started = perf_counter_ns()
                result = shared.serve(query, now=clock.now())
                row.update(
                    returned=True,
                    elapsed_ns=perf_counter_ns() - started,
                    actor_version=result.actor_version,
                    observed_generation=result.generation,
                    cache_hit=result.cache_hit,
                    prediction=result.prediction.tolist(),
                )
                if (result.actor_version, result.generation) != (VERSION[generation], generation):
                    raise ValueError("serving returned a stale generation")

            old_cursor: str | None = None
            training_ids: set[tuple[str, str]] = set()
            for index in range(2):
                budget.before_final()
                phase: dict[str, Any] = dict(phase=index, polls=[], publication=None)
                report["phases"].append(phase)
                clock.advance_to(10 + index * 10)
                sample = _observation(index, clock, VERSION[index])
                runtime.record_experience(sample)
                training_ids.add((sample.episode_id, sample.sample_id))
                wait = shared.train_action("wait")
                phase["polls"].append(asdict(wait))
                if wait.training.updates:
                    raise ValueError("wait applied an unarrived training packet")
                clock.advance_to(clock.now() + 1)
                runtime.record_label(
                    LabelArrival(
                        f"label-{index}",
                        sample.sample_id,
                        sample.episode_id,
                        clock.now(),
                        VERSION[index],
                        _targets(sample.features),
                    )
                )
                with gate.serving():
                    deferred = shared.train_action("wake")
                phase["polls"].append(asdict(deferred))
                if (
                    deferred.training.updates
                    or deferred.training.deferred_reason != "serving_active"
                ):
                    raise ValueError("serving lease did not defer the first wake")
                phase["train_attempted_rows"] = len(sample.features)
                wake = shared.train_action("wake")
                phase["polls"].append(asdict(wake))
                if (
                    len(wake.training.updates) != 1
                    or wake.training.updates[0].sample_id != sample.sample_id
                ):
                    raise ValueError("wake did not apply the exact original arrived packet")
                phase["train_rows_returned"] = len(sample.features)
                serve(f"before-{index + 1}", index)
                new = _guard("new", index, clock.now(), (-0.7, 0.7), 0.25)
                old = _guard("old", index, clock.now(), (-0.3, 0.3), -0.25)
                phase["guard_attempted"] = True
                try:
                    ticket = controller.prepare(
                        runtime, new, old, now=clock.now(), training_ids=frozenset(training_ids)
                    )
                except PromotionRejected as error:
                    phase["guard"] = asdict(error.report)
                    raise
                phase["guard"] = asdict(ticket.report)
                published = controller.commit(runtime, ticket)
                phase["publication"] = asdict(published)
                serve(f"after-{index + 1}", index + 1)
                if index == 0:
                    gate.pause()
                    old_cursor = _digest(original._inbox.capture_cursor())
                    before_handoff = shared.adaptation_snapshot()
                    runtime = controller.start_candidate(
                        shared, published, candidate_version=VERSION[2]
                    )
                    if shared.adaptation_snapshot() != before_handoff:
                        raise ValueError("candidate handoff changed lifetime action charges")
                    gate.resume()
                    serve("after-handoff", 1)
                    stale = _observation(0, clock, VERSION[0], sample="stale-old-source")
                    try:
                        original.record_experience(stale)
                    except ValueError as error:
                        report["stale_observation"] = dict(
                            version=stale.model_version, reason=str(error)
                        )
                        if "retired" not in str(error):
                            raise
                    else:
                        raise ValueError("retired owner unexpectedly accepted old feedback")
            try:
                shared.train_action("wake")
            except ValueError as error:
                report["quota_refusal"] = str(error)
                if "decision quota exhausted" not in str(error):
                    raise
            else:
                raise ValueError("spent decision envelope accepted another wake")
            serve("after-quota-refusal", 2)
            report["source_unchanged"] = source_digest == _digest(source.snapshot_state())
            report["old_cursor_unchanged"] = old_cursor == _digest(original._inbox.capture_cursor())
            if not report["source_unchanged"] or not report["old_cursor_unchanged"]:
                raise ValueError("source or retired cursor changed across publication")
            budget.before_final()
            budget.complete_memory()
            report["complete"] = True
        except (RuntimeError, ValueError, FloatingPointError) as error:
            report["error"] = f"{type(error).__name__}: {error}"
        finally:
            if gate is not None:
                report["sharing"] = asdict(gate.snapshot())
            if shared is not None:
                try:
                    report["lifetime_actions"] = asdict(shared.adaptation_snapshot().progress)
                except ValueError as error:
                    report["lifetime_actions"] = None
                    report["lifetime_actions_error"] = str(error)
            budget.record_memory_snapshot()
            report["native_updates"] = budget.updates_completed
            report["replay_rows"] = budget.replay_examples_completed
            segment = budget.process_rss_segment
            report["process_rss"] = None if segment is None else asdict(segment)
    return report
