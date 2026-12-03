"""Run the fixed OptDigits domain-incremental conventional baseline."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic
from typing import Any

from src.adapters.perceptron_learner import PerceptronLearner
from src.app.actor_shadow import StableActor
from src.app.coupled_attribution import AttributionStream
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.categorical_perceptron import PerceptronPolicy, predict_perceptron
from src.core.categorical_probability_scores import probability_scores
from src.infra.optdigits_stream import (
    BATCHES_PER_PHASE,
    CLASSES,
    DEVELOPMENT_ROWS_PER_CLASS,
    FEATURE_COUNT,
    ORDER_SEED,
    PHASES,
    ROWS_PER_CLASS_PER_BATCH,
    SOURCE_BYTES,
    SOURCE_ROWS,
    SOURCE_SHA256,
    SOURCE_URL,
    read_optdigits_stream,
)
from src.shared.process_memory import ProcessRssSampler


CHECKPOINTS = tuple(i * BATCHES_PER_PHASE for i in range(len(PHASES) + 1))
LABEL_DELAY = 2
TRAIN_ROWS = CHECKPOINTS[-1] * CLASSES * ROWS_PER_CLASS_PER_BATCH
DEV_CALLS = 2 * len(CHECKPOINTS)
DEV_ROWS = DEV_CALLS * CLASSES * DEVELOPMENT_ROWS_PER_CLASS
MAX_SECONDS = 45
MAX_RSS = 256 * 1024**2
MAX_REPORT_BYTES = 256 * 1024


def describe() -> dict[str, Any]:
    return {
        "protocol": "optdigits_domain_incremental_perceptron_v1",
        "source": {
            "doi": "10.24432/C50P49",
            "license": "CC BY 4.0",
            "training_url": SOURCE_URL,
            "byte_count": SOURCE_BYTES,
            "sha256": SOURCE_SHA256,
            "row_count": SOURCE_ROWS,
        },
        "setting": "domain-incremental; shared 10-class output; no task or domain ID input",
        "learner": "zero-initialized multiclass perceptron, unit mistake rule",
        "transform": {"A": "pixels / 16", "B": "pixels / 16, cyclic shift right two columns"},
        "phases": list(PHASES),
        "label_delay": LABEL_DELAY,
        "source_split": "first distinct pixel row retained; per class 108 TRAIN, 12 dev A, 12 dev B",
        "order_seed": ORDER_SEED,
        "checkpoints": list(CHECKPOINTS),
        "training": {"updates": CHECKPOINTS[-1], "rows": TRAIN_ROWS, "rows_per_batch": 30},
        "development": {"calls": DEV_CALLS, "rows": DEV_ROWS, "after_training_only": True},
        "official_test_opened": False,
        "probe_calls": 0,
        "final_calls": 0,
        "replay_allowed": False,
        "promotion_allowed": False,
        "max_seconds": MAX_SECONDS,
        "max_rss_bytes": MAX_RSS,
    }


def run(source_path: Path) -> dict[str, Any]:
    started = monotonic()
    work = dict(
        development_calls_attempted=0,
        development_calls_completed=0,
        development_rows_attempted=0,
        development_rows_completed=0,
    )
    readouts: list[dict[str, Any]] = []
    report: dict[str, Any] = dict(
        status="incomplete",
        reason=None,
        protocol=describe(),
        work=work,
        development=readouts,
        stream=None,
    )
    stream = None
    with ProcessRssSampler(interval_seconds=0.02) as memory:
        budget = ToyBudgetSession(
            ToyExecutionBudget(
                max_training_updates=CHECKPOINTS[-1],
                max_wall_seconds=MAX_SECONDS,
                max_process_rss_bytes=MAX_RSS,
            ),
            monotonic,
        )
        budget.attach_memory(memory)
        try:
            budget.before_final()
            data = read_optdigits_stream(source_path)
            report["roster"] = {
                "raw_duplicate_rows_removed": data.raw_duplicate_rows,
                "training_batches": [list(batch.row_ids) for batch in data.training],
                "development_indices": {part.domain: part.indices for part in data.development},
            }
            learner = PerceptronLearner(PerceptronPolicy(FEATURE_COUNT, CLASSES))
            source_before = learner.snapshot_state()
            actor = StableActor(learner, version="optdigits-original-v1")
            actor_before = actor.snapshot_state()
            stream = AttributionStream(
                learner,
                data.training,
                (),
                checkpoint_updates=CHECKPOINTS,
                label_delay=LABEL_DELAY,
                budget=budget,
                training_only=True,
                actor=actor,
            )
            states = [stream.candidate_snapshot()]
            for update in CHECKPOINTS[1:]:
                stream.run_until(update)
                state = stream.candidate_snapshot()
                states.append(state)
                if (state.completed_updates, state.training_examples) != (
                    update,
                    update * CLASSES * ROWS_PER_CLASS_PER_BATCH,
                ):
                    raise ValueError("training checkpoint does not have the fixed dose")
            report["stream"] = completed = stream.finish()
            if (
                completed["training_examples"] != TRAIN_ROWS
                or completed["score_forward_calls"] != 0
                or completed["evaluation_scope"] != "training_only"
                or budget.updates_completed != CHECKPOINTS[-1]
                or budget.replay_examples_completed
            ):
                raise ValueError("stream did not seal with the declared TRAIN-only work")
            timing = [
                (
                    receipt["observed_at"],
                    receipt["arrived_at"],
                    receipt["applied_at"],
                    receipt["update_number"],
                )
                for receipt in completed["applied_updates"]
            ]
            if timing != [
                (tick, tick + LABEL_DELAY, tick + LABEL_DELAY, tick + 1)
                for tick in range(CHECKPOINTS[-1])
            ]:
                raise ValueError("stream receipts differ from the fixed causal sequence")

            for state in states:
                for batch in data.development:
                    budget.before_final()
                    rows = len(batch.indices)
                    if (
                        work["development_calls_attempted"] >= DEV_CALLS
                        or work["development_rows_attempted"] + rows > DEV_ROWS
                    ):
                        raise ValueError("development score allowance exhausted")
                    work["development_calls_attempted"] += 1
                    work["development_rows_attempted"] += rows
                    predicted = predict_perceptron(state, batch.features)
                    work["development_calls_completed"] += 1
                    work["development_rows_completed"] += rows
                    readouts.append(
                        dict(
                            update=state.completed_updates,
                            domain=batch.domain,
                            rows=rows,
                            **probability_scores(predicted, batch.targets, CLASSES),
                        )
                    )
            if (
                work["development_calls_completed"] != DEV_CALLS
                or work["development_rows_completed"] != DEV_ROWS
            ):
                raise ValueError("development scores do not match the frozen roster")
            report["source_unchanged"] = learner.snapshot_state() == source_before
            report["actor_unchanged"] = actor.snapshot_state() == actor_before
            if not report["source_unchanged"] or not report["actor_unchanged"]:
                raise ValueError("source learner or serving actor changed")
            accuracy = {(row["domain"], row["update"]): row["accuracy"] for row in readouts}
            report["accuracy_deltas"] = {
                "A_acquisition": accuracy["A", 12] - accuracy["A", 0],
                "B_acquisition": accuracy["B", 24] - accuracy["B", 12],
                "A_loss_during_B": accuracy["A", 12] - accuracy["A", 24],
                "A_return": accuracy["A", 36] - accuracy["A", 24],
                "B_change_after_A_return": accuracy["B", 36] - accuracy["B", 24],
            }
            report["committed_mistake_updates"] = states[-1].mistake_updates
            budget.before_final()
            report["status"] = "complete"
        except Exception as error:
            report["reason"] = f"{type(error).__name__}: {error}"[:512]
        finally:
            work["charged_training_updates"] = budget.updates_completed
            work["charged_replay_rows"] = budget.replay_examples_completed
            if stream is not None:
                work["stream_completed_updates"] = stream.completed_updates
    report["process_rss"] = None
    if memory.peak_bytes is not None:
        report["process_rss"] = asdict(memory.snapshot())
    report["elapsed_seconds"] = monotonic() - started
    if report["status"] == "complete" and (
        memory.peak_bytes is None
        or memory.peak_bytes > MAX_RSS
        or report["elapsed_seconds"] >= MAX_SECONDS
    ):
        report.update(status="incomplete", reason="OptDigits final resource cap exceeded")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--source", type=Path, help="pinned UCI optdigits.tra file")
    parser.add_argument("--output", type=Path, help="new JSON report path")
    args = parser.parse_args(argv)
    if args.describe:
        if args.source is not None or args.output is not None:
            parser.error("--describe does not read source or write output")
        print(json.dumps(describe(), indent=2))
        return 0
    if args.source is None or args.output is None or not args.output.parent.is_dir():
        parser.error("supply --source and a new --output path in an existing directory")
    with args.output.open("x", encoding="utf8", newline="\n") as output:
        report = run(args.source)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if len(payload.encode("utf-8")) > MAX_REPORT_BYTES:
            raise ValueError("OptDigits report exceeds 256 KiB")
        output.write(payload)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
