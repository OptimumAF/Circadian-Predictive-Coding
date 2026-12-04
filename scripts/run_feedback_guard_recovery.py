"""Exercise one fixed incorrect-feedback and native candidate recovery case."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter, perf_counter_ns
from typing import Any

import numpy as np

from src.adapters.native_wake_publication import POLICY, _features, _guard, _source, _targets
from src.adapters.promotion_rejection_demo import _controller, _digest
from src.app.actor_shadow import ActorShadowRuntime
from src.app.resource_sharing import ResourceSharedRuntime, ServingPriorityGate
from src.app.serving_promotion import PromotableActor, PromotionRejected
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.adaptation_action import AdaptationAction, AdaptationEnvelope
from src.core.experience import Experience, ExperiencePermissions, LabelArrival, LogicalClock
from src.core.resource_sharing import SharingLimits
from src.core.serving_ports import ServingConfiguration
from src.shared.process_memory import ProcessRssSampler

TRAIN = ((-0.9, -0.5, 0.5, 0.9), (-0.85, -0.45, 0.45, 0.85), (-0.8, -0.4, 0.4, 0.8))
VERSIONS = ("feedback-incumbent", "feedback-candidate")
DECISIONS = 7
UPDATES = 3
WALL = 20
RSS = 256 * 1024**2
REPORT_BYTES = 1024**2


def describe() -> dict[str, Any]:
    return dict(
        protocol="finite_native_feedback_recovery_v1",
        train_x0=TRAIN,
        train_target="sign(x0), with all labels flipped only for the first packet",
        arrival_delay_ticks=1,
        learner=dict(family="numpy_bp", seed=23, rate=0.15, features=2, hidden=4),
        guarded_x0=dict(new=(-0.7, 0.7), old=(-0.3, 0.3)),
        guarded_policy=asdict(POLICY),
        serving_x0=(-0.6, 0.6),
        candidate_probe_x0=(-0.6, 0.6),
        deliberate_lease_deferral="first packet only",
        publish_only_after_final_guard=True,
        limits=dict(
            decisions=DECISIONS,
            updates=UPDATES,
            train_rows=12,
            guard_attempts=3,
            private_forward_calls=3,
            serving_requests=6,
            wall_seconds=WALL,
            sampled_rss_bytes=RSS,
            report_bytes=REPORT_BYTES,
        ),
    )


def run() -> dict[str, Any]:
    began = perf_counter()
    result: dict[str, Any] = dict(
        protocol=describe(),
        status="incomplete",
        error=None,
        stages=[],
        serving=[],
        publication=None,
    )
    budget = ToyBudgetSession(
        ToyExecutionBudget(
            max_training_updates=UPDATES,
            max_wall_seconds=WALL,
            max_process_rss_bytes=RSS,
        ),
        perf_counter,
    )
    with ProcessRssSampler() as sampler:
        budget.attach_memory(sampler)
        clock = LogicalClock()
        gate = ServingPriorityGate(SharingLimits(1, UPDATES, 1), resource_available=lambda: True)
        source = _source()
        source_receipt = _digest(source.snapshot_state())
        actor = PromotableActor(
            source,
            version=VERSIONS[0],
            configuration=ServingConfiguration(4, 2),
            feature_digest=_digest,
            metadata={"scope": "native_feedback_recovery"},
        )
        runtime = ActorShadowRuntime(
            source,
            actor_version=VERSIONS[0],
            candidate_version=VERSIONS[1],
            clock=clock,
            budget=budget,
            max_experiences=UPDATES,
            max_consolidations=0,
            actor=actor,
        )
        shared = ResourceSharedRuntime(
            runtime,
            gate,
            action_envelope=AdaptationEnvelope(
                (AdaptationAction("wait"), AdaptationAction("wake", 1)), DECISIONS, UPDATES
            ),
        )
        controller = _controller(actor, source, policy_override=POLICY)
        query = _features((-0.6, 0.6), 0.15)
        incumbent = actor.serving_snapshot()

        def serve(label: str, generation: int) -> list[list[float]]:
            row: dict[str, Any] = dict(label=label, attempted=True, returned=False)
            result["serving"].append(row)
            began = perf_counter_ns()
            read = shared.serve(query, now=clock.now())
            row.update(
                returned=True,
                elapsed_ns=perf_counter_ns() - began,
                generation=read.generation,
                version=read.actor_version,
                cache_hit=read.cache_hit,
                prediction=read.prediction.tolist(),
            )
            if (read.actor_version, read.generation) != (VERSIONS[generation], generation):
                raise ValueError("serving version diverged from guarded publication")
            return row["prediction"]

        try:
            expected = serve("before-feedback", 0)
            published = 0
            for index, coordinates in enumerate(TRAIN):
                budget.before_final()
                clock.advance_to(10 * (index + 1))
                batch = Experience(
                    f"feedback-batch-{index}",
                    "feedback-recovery-train",
                    clock.now(),
                    VERSIONS[0],
                    _features(coordinates),
                    "train",
                    ExperiencePermissions(training=True),
                )
                row: dict[str, Any] = dict(
                    stage=index,
                    sample_id=batch.sample_id,
                    inverted=index == 0,
                    polls=[],
                    train_rows_returned=0,
                    private_forward_attempts=0,
                    private_forward_returns=0,
                )
                result["stages"].append(row)
                runtime.record_experience(batch)
                waiting = shared.train_action("wait")
                row["polls"].append(asdict(waiting))
                if waiting.training.updates:
                    raise ValueError("wait consumed a packet before its label arrived")

                clock.advance_to(clock.now() + 1)
                labels = _targets(batch.features)
                if index == 0:
                    labels = 1.0 - labels
                runtime.record_label(
                    LabelArrival(
                        f"feedback-label-{index}",
                        batch.sample_id,
                        batch.episode_id,
                        clock.now(),
                        VERSIONS[0],
                        labels,
                    )
                )
                if index == 0:
                    with gate.serving():
                        deferred = shared.train_action("wake")
                    row["polls"].append(asdict(deferred))
                    if (
                        deferred.training.updates
                        or deferred.training.deferred_reason != "serving_active"
                    ):
                        raise ValueError("serving lease failed to defer the first wake")
                row["train_rows_attempted"] = len(batch.features)
                wake = shared.train_action("wake")
                row["polls"].append(asdict(wake))
                if (
                    len(wake.training.updates) != 1
                    or wake.training.updates[0].sample_id != batch.sample_id
                ):
                    raise ValueError("wake did not consume the one arrived TRAIN packet")
                row["train_rows_returned"] = len(batch.features)

                candidate = runtime.candidate_snapshot()
                probe = source.fork()
                probe.restore_state(candidate.state)
                row["private_forward_attempts"] += 1
                predicted = probe.predict(query)
                if not np.isfinite(predicted).all() or predicted.shape != (2, 1):
                    raise ValueError("private candidate returned an invalid forecast")
                row["private_forward_returns"] += 1
                row["private_prediction"] = predicted.tolist()
                if serve(f"after-wake-{index}", 0) != expected:
                    raise ValueError("unpublished candidate changed served predictions")
                if _digest(actor.serving_snapshot().model_state) != _digest(incumbent.model_state):
                    raise ValueError("incumbent model changed before publication")

                new = _guard("new", index, clock.now(), (-0.7, 0.7), 0.25)
                old = _guard("old", index, clock.now(), (-0.3, 0.3), -0.25)
                row["guard_attempted"] = True
                try:
                    ticket = controller.prepare(
                        runtime, new, old, now=clock.now(), training_ids=frozenset()
                    )
                except PromotionRejected as error:
                    row["guard"] = asdict(error.report)
                else:
                    row["guard"] = asdict(ticket.report)
                    if index + 1 == len(TRAIN):
                        result["publication"] = asdict(controller.commit(runtime, ticket))
                        published = 1
                    else:
                        controller.discard(ticket)
                        row["accepted_ticket_discarded"] = True
                if index == 0:
                    decision = row["guard"]["decision"]
                    if (
                        predicted[0, 0] <= predicted[1, 0]
                        or decision["accepted"]
                        or not {"new_task_gain", "old_task_retention"}.issubset(decision["reasons"])
                    ):
                        raise ValueError(
                            "incorrect feedback failed to trigger the specified utility refusal"
                        )

            try:
                shared.train_action("wake")
            except ValueError as error:
                if "decision quota exhausted" not in str(error):
                    raise
                result["spent_quota_refusal"] = str(error)
            else:
                raise ValueError("spent lifetime decision quota admitted a further wake")
            terminal = serve("terminal", published)
            if not published and terminal != expected:
                raise ValueError("terminal served output changed without a publication")
            result["source_unchanged"] = _digest(source.snapshot_state()) == source_receipt
            if not result["source_unchanged"]:
                raise ValueError("initial source was mutated")
            budget.before_final()
            budget.complete_memory()
            result["status"] = "complete"
        except (RuntimeError, ValueError, FloatingPointError) as error:
            result["error"] = f"{type(error).__name__}: {error}"
        finally:
            budget.record_memory_snapshot()
            result["elapsed_seconds"] = perf_counter() - began
            progress = shared.adaptation_snapshot().progress
            result["action_progress"] = asdict(progress)
            result["sharing"] = asdict(gate.snapshot())
            result["native_updates"] = budget.updates_completed
            if budget.process_rss_segment is not None:
                result["host"] = asdict(budget.process_rss_segment)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true")
    mode.add_argument("--output", type=Path)
    options = parser.parse_args(argv)
    if options.describe:
        print(json.dumps(describe(), indent=2, allow_nan=False))
        return 0
    try:
        with options.output.open("xb") as output:
            result = run()
            raw = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
            if len(raw) > REPORT_BYTES:
                raise ValueError("recovery report exceeds its byte budget")
            output.write(raw)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
