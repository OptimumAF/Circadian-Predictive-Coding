"""Fixed CPU availability and process RSS check at an exhausted consolidation quota."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np

from scripts.consolidation_pressure import pressure
from src.adapters.perceptron_learner import PerceptronLearner
from src.app.actor_shadow import ActorShadowRuntime
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.actor_ports import ConsolidatedState
from src.core.categorical_perceptron import PerceptronPolicy, PerceptronSnapshot
from src.core.experience import Experience, ExperiencePermissions, LabelArrival, LogicalClock
from src.core.learner_ports import TrainingDiagnostic
from src.shared.process_memory import ProcessRssSampler

ATTEMPTS = 256
BLOCKS = 32
BLOCK_SIZE = 256
GROWTH_LIMIT = 8 * 1024**2
BUDGET = ToyExecutionBudget(
    max_training_updates=1, max_wall_seconds=30, max_process_rss_bytes=128 * 1024**2
)


class _Refused(Exception):
    """Expected proposal failure, separate from runtime errors."""


def _exercise(
    report: dict[str, Any], budget: ToyBudgetSession, memory: ProcessRssSampler, concurrent: bool
) -> None:
    source = PerceptronLearner(PerceptronPolicy(2, 3))
    initial = source.snapshot_state()
    clock = LogicalClock()
    runtime = ActorShadowRuntime(
        source,
        actor_version="actor",
        candidate_version="candidate",
        clock=clock,
        budget=budget,
        max_experiences=1,
        max_consolidations=ATTEMPTS,
    )
    features = np.array([[1.0, -1.0]])

    def serve() -> None:
        report["reads_attempted"] += 1
        result = runtime.actor.predict(features)
        if result.actor_version != "actor" or not np.array_equal(
            result.prediction, np.full((1, 3), 1 / 3)
        ):
            raise ValueError("serving version or output changed")
        report["reads"] += 1

    def propose(state: PerceptronSnapshot) -> ConsolidatedState[PerceptronSnapshot]:
        report["proposals"] += 1
        if report["proposals"] > ATTEMPTS or state != initial:
            raise ValueError("unexpected proposal or candidate state")
        if report["proposals"] % 4:
            raise _Refused
        return ConsolidatedState(state, TrainingDiagnostic("unchanged_control", 0.0))

    for i in range(1, ATTEMPTS + 1):
        try:
            runtime.consolidate(f"try-{i}", propose)
        except _Refused:
            report["failures"] += 1
        else:
            report["commits"] += 1
        serve()
    cursor = runtime.capture_consolidation_cursor()
    candidate = runtime.candidate_snapshot()
    if (
        cursor.attempted_ids != tuple(sorted(f"try-{i}" for i in range(1, ATTEMPTS + 1)))
        or [r.attempt_number for r in cursor.consolidations] != list(range(4, ATTEMPTS + 1, 4))
        or candidate.state != initial
        or report["proposals"] != ATTEMPTS
        or report["failures"] != ATTEMPTS * 3 // 4
    ):
        raise ValueError("proposal history mismatch")
    report["initial_revision"] = cursor.revision

    def checkpoint() -> None:
        rss = memory.sample()
        if rss is None:
            raise ValueError("unavailable RSS")
        samples = report["boundary_rss_bytes"]
        samples.append(rss)
        # Conservatively include the fill phase in the observed high-water mark.
        if memory.snapshot().peak_bytes - samples[0] > GROWTH_LIMIT:
            raise ValueError("post-quota RSS growth")
        budget.before_final()

    def refuse(index: int) -> None:
        duplicate = index % 2 == 0
        event = f"try-{(index // 2) % ATTEMPTS + 1}" if duplicate else f"extra-{index}"
        expected = (
            "duplicate consolidation event_id"
            if duplicate
            else "consolidation attempt quota exhausted"
        )
        report["refusals_attempted"] += 1
        try:
            runtime.consolidate(event, propose)
        except ValueError as exc:
            if str(exc) != expected:
                raise
        else:
            raise ValueError("unexpected admission")
        report["duplicates" if duplicate else "exhausted"] += 1

    def verify(total: int) -> None:
        # Refusals advance the ownership revision, but cannot add IDs or receipts.
        expected_revision = cursor.revision + total
        if (
            runtime.capture_consolidation_cursor() != replace(cursor, revision=expected_revision)
            or runtime.candidate_snapshot() != candidate
        ):
            raise ValueError("refused work changed bounded history or state")
        report["last_refusal_revision"] = expected_revision
        checkpoint()

    checkpoint()
    if concurrent:
        pressure(serve, refuse, verify, report, max_calls=20_000_000)
        window = report["pressure"]
        if (
            not window["reader_stopped"]
            or window["reads"] + ATTEMPTS != report["reads"]
            or window["refusals"] != report["refusals_attempted"]
            or report["last_refusal_revision"] != cursor.revision + window["refusals"]
            or report["proposals"] != ATTEMPTS
        ):
            raise ValueError("concurrent refusal accounting mismatch")
    else:
        for block in range(BLOCKS):
            for index in range(block * BLOCK_SIZE, (block + 1) * BLOCK_SIZE):
                refuse(index)
                serve()
            verify((block + 1) * BLOCK_SIZE)

    runtime.record_experience(
        Experience(
            "one", "episode", 1, "actor", features, "train", ExperiencePermissions(training=True)
        )
    )
    runtime.record_label(LabelArrival("label", "one", "episode", 3, "actor", np.array([[2.0]])))
    clock.advance_to(3)
    report["wake_receipts"] = len(runtime.train_ready())
    final = runtime.candidate_snapshot()
    serve()
    if (
        report["wake_receipts"] != 1
        or final.wake_updates != 1
        or final.state.training_examples != 1
        or final.state.mistake_updates != 1
        or runtime.actor.snapshot_state().state != initial
        or source.snapshot_state() != initial
    ):
        raise ValueError("wake recovery or source isolation failed")


def run(*, concurrent: bool = False) -> dict[str, Any]:
    limits = replace(BUDGET, max_wall_seconds=90) if concurrent else BUDGET
    budget = ToyBudgetSession(limits, monotonic)
    memory = ProcessRssSampler()
    report: dict[str, Any] = dict(
        status="incomplete",
        budget=asdict(limits),
        growth_limit_bytes=GROWTH_LIMIT,
        attempts_limit=ATTEMPTS,
        proposals=0,
        failures=0,
        commits=0,
        duplicates=0,
        exhausted=0,
        refusals_attempted=0,
        reads_attempted=0,
        reads=0,
        boundary_rss_bytes=[],
    )
    if not concurrent:
        report.update(blocks=BLOCKS, block_size=BLOCK_SIZE)
    try:
        with memory:
            budget.attach_memory(memory)
            _exercise(report, budget, memory, concurrent)
            budget.before_final()
        budget.complete_memory()
        budget.before_final()
        if memory.snapshot().peak_bytes - report["boundary_rss_bytes"][0] > GROWTH_LIMIT:
            raise ValueError("post-quota RSS growth")
        report["status"] = "complete"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"[:512]
    report.update(
        elapsed_seconds=monotonic() - budget.started_at,
        updates=budget.updates_completed,
        process_rss=asdict(memory.snapshot()) if memory.start_bytes is not None else None,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--concurrent", action="store_true", help="serve during 12 five-second refusal intervals"
    )
    args = parser.parse_args()
    with args.output.open("xb") as stream:
        report = run(concurrent=args.concurrent)
        data = (json.dumps(report, allow_nan=False, indent=2) + "\n").encode()
        if len(data) > 32768:
            raise ValueError("oversize receipt")
        stream.write(data)
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
