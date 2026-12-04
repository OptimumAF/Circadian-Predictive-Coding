"""One saved-public21 correction intervention through the existing pipeline."""

import argparse
from dataclasses import asdict
import importlib
import json
import math
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import numpy as np

from scripts import maniskill_continuous_smoke as smoke
from src.core.continuous_bc import OBJECTIVE
from src.core.pick_cube_corrections import (
    PROVENANCE,
    PickCubeCorrectionBatch,
    PickCubeCorrectionLabel,
)
from src.core.pick_cube_public_vectors import public_vector_projection
from src.core.pick_cube_rgb_features import pick_cube_rgb_recipe

saved = importlib.import_module(
    "artifacts.runs.public-vector-mlp-depth-native-20261019.native_case"
)
prior, exact = saved.prior, saved.depth.exact_json
stage = Path(__file__).resolve().parent
BASELINE_STAGE = stage.parent / "public-vector-mlp-depth-native-20261019"


def validate_collection(raw, teacher, initial, audit_row):
    saved.validate_rollout(
        raw,
        teacher,
        19,
        initial.policy,
        initial.completed_updates,
        initial.training_examples,
        audit_row,
    )
    audit_row["qualified"] = False
    episode = prior.trace.episode_from_trace(raw, teacher, 19)
    corrections = raw["corrections"]
    labels = tuple(
        PickCubeCorrectionLabel(v["step"], tuple(v["observation"]), tuple(v["target"]), v["stage"])
        for v in corrections["labels"]
    )
    batch = PickCubeCorrectionBatch(19, episode, labels)
    rows = len(labels)
    assert corrections["provenance"] == PROVENANCE
    assert exact(corrections["train_seed"], 19)
    for name in (
        "geometry_attempts",
        "geometry_returns",
        "teacher_action_attempts",
        "teacher_actions",
        "teacher_schedule_steps",
    ):
        assert exact(corrections[name], rows), name
    for label, retained in zip(labels, corrections["labels"], strict=True):
        assert exact(
            retained,
            dict(
                asdict(label),
                observed_at=label.observed_at,
                labels_arrived_at=label.labels_arrived_at,
            ),
        ), "retained correction label/clock differs"
    batch.training_pairs(now=2 * rows - 1)
    assert exact(
        corrections["batch"],
        dict(
            train_seed=19,
            episode_id=episode.episode_id,
            rows=rows,
            labels_arrived_at=2 * rows - 1,
        ),
    )
    audit_row["queries"] = {
        name: value for name, value in corrections.items() if name not in ("labels", "batch")
    }
    audit_row["qualified"] = True
    return batch


def validate_update(report, batch, initial, audit):
    rows = len(batch.labels)
    assert report["complete"] is True and report["provenance"] == PROVENANCE
    assert report["protocol_id"] == "continuous_correction_8_v1"
    assert exact(report["source_updates"], initial.completed_updates)
    assert exact(report["source_training_rows"], initial.training_examples)
    assert exact(report["policy"], asdict(initial.policy))
    observed, arrived = 2 * rows - 2, 2 * rows - 1
    assert exact(report["observed_at"], observed) and exact(report["labels_arrived_at"], arrived)
    assert exact(
        report["settings"],
        dict(
            max_training_updates=8,
            reference_replay_rows=0,
            fit_calls=0,
            promotion_calls=0,
            simulator_calls=0,
            guard_reads=0,
            probe_reads=0,
            final_reads=0,
        ),
    )
    assert exact(
        report["progress"],
        dict(updates_completed=8, replay_examples_completed=0, next_tick=arrived + 1),
    )
    assert len(report["events"]) == len(report["applied_updates"]) == 8
    for index, (event, receipt) in enumerate(
        zip(report["events"], report["applied_updates"], strict=True)
    ):
        assert exact(event["index"], index)
        assert event["update_attempted"] is event["success_validated"] is True
        assert exact(event["applied"], [receipt])
        for name, expected in dict(
            sample_id=f"corrective-batch-{index}",
            event_id=f"corrective-label-{index}",
            episode_id=batch.episode.episode_id,
            observed_at=observed,
            arrived_at=arrived,
            applied_at=arrived,
            update_number=index + 1,
            actor_version="actor-0",
            learner_version="candidate-0",
        ).items():
            assert exact(receipt[name], expected), name
        assert type(receipt["diagnostic"]["value"]) in (int, float)
        assert receipt["diagnostic"]["definition"] == OBJECTIVE
        assert math.isfinite(receipt["diagnostic"]["value"]) and receipt["diagnostic"]["value"] >= 0
    p = 1668
    for name, expected in dict(
        optimizer_updates=8,
        training_rows=8 * rows,
        unique_correction_rows=rows,
        repeated_training_rows=7 * rows,
        reference_replay_rows=0,
        fit_calls=0,
        forward_passes=8,
        forward_rows=8 * rows,
        backward_passes=8,
        backward_rows=8 * rows,
        normalization_calls=8,
        normalization_rows=8 * rows,
        normalization_values=8 * rows * 21,
        gradient_values=8 * p,
        gradient_numeric_bytes=64 * p,
        dense_multiply_accumulates=8 * rows * 3456,
        model_numeric_bytes_per_owner=16 * p,
        statistics_numeric_bytes_per_owner=336,
        named_model_owners=4,
        inbox_feature_target_numeric_bytes=8 * rows * 25 * 8,
    ).items():
        assert exact(report["work"][name], expected), name
    assert exact(
        report["input_projection"],
        dict(
            projection=asdict(public_vector_projection()),
            source_recipe=asdict(pick_cube_rgb_recipe()),
            source_episode_id=batch.episode.episode_id,
            source_spec=asdict(batch.episode.spec),
            model_spec=asdict(initial.policy.spec),
            work=dict(
                observation_projections=2 * rows,
                source_values_validated=2 * rows * 789,
                projected_values=2 * rows * 21,
                projected_numeric_bytes=2 * rows * 21 * 8,
                projected_label_observation_values=rows * 21,
                projected_label_target_values=rows * 4,
                projected_label_observation_numeric_bytes=rows * 21 * 8,
                projected_label_target_numeric_bytes=rows * 4 * 8,
            ),
        ),
    )
    audit.update(
        optimizer_updates=8, new_label_rows=rows, training_rows=8 * rows, update_validated=True
    )


def run_adaptation(owner, warm, new, initial, audit):
    """Validate pipeline boundaries without collecting, updating or scheduling here."""
    original_rollout, original_update = (
        smoke.run_frozen_rollout,
        smoke.run_continuous_correction_update,
    )
    previous = None
    collection_batch: PickCubeCorrectionBatch | None = None
    audit["rollouts"] = []

    def check_preceding(*, require_update=False):
        prior.same_state(initial, owner)
        if previous is not None:
            path, observed = previous
            assert exact(prior.read_json(path, 4 * 1024**2), observed), (
                "preceding retained trace changed"
            )
        if require_update:
            retained_update = prior.read_json(stage / "adaptation" / "update.json", 256 * 1024)
            assert exact(retained_update, audit["update_observed"]), "retained paid update changed"

    def rollout(output, **options):
        nonlocal previous, collection_batch
        path = output
        model = options["learner"]
        collecting = options.get("corrective_queries", False)
        before = model.snapshot_state()
        check_preceding(require_update=not collecting)  # After getters, before native work.
        seed = options["train_seed"]
        teacher = warm if seed == 17 else new
        if collecting:
            expected_rows = initial.training_examples
        else:
            assert collection_batch is not None
            expected_rows = initial.training_examples + 8 * len(collection_batch.labels)
        assert before.policy == initial.policy
        assert before.completed_updates == initial.completed_updates + (0 if collecting else 8)
        assert before.training_examples == expected_rows
        row = dict(seed=seed, path=path.name, attempted=True, returned=False, qualified=False)
        audit["rollouts"].append(row)
        result = original_rollout(path, **options)
        row.update(returned=True, observed=smoke._rollout_summary(result, seed))
        if collecting and type(result.report.get("corrections")) is dict:
            labels = result.report["corrections"].get("labels")
            audit["new_label_rows"] = len(labels) if type(labels) is list else None
        prior.same_state(before, model)
        check_preceding(require_update=not collecting)
        raw = prior.read_json(path, 4 * 1024**2)
        assert exact(raw, result.report), "returned/retained trace differs"
        if collecting:
            collection_batch = validate_collection(raw, teacher, initial, row)
            assert type(result.corrections) is PickCubeCorrectionBatch
            assert exact(asdict(result.corrections), asdict(collection_batch))
        else:
            saved.validate_rollout(
                raw,
                teacher,
                seed,
                initial.policy,
                initial.completed_updates + 8,
                expected_rows,
                row,
            )
        previous = path, raw
        return result

    def update(source, batch, *, now: int, **options):
        check_preceding()  # Pipeline owner getters have already run; gate SGD here.
        assert source is owner and collection_batch is not None
        assert exact(asdict(batch), asdict(collection_batch)), "released raw batch changed"
        assert exact(now, collection_batch.labels[-1].labels_arrived_at)
        audit.update(update_attempted=True, optimizer_updates=None, training_rows=None)
        result = original_update(source, batch, now=now, **options)
        audit["update_observed"] = result.report  # Preserve paid receipts before assertions.
        progress = result.report.get("progress")
        paid = progress.get("updates_completed") if type(progress) is dict else None
        receipts = result.report.get("applied_updates")
        count = len(receipts) if type(receipts) is list else None
        audit["observed_paid_receipt_count"] = count
        if type(paid) is int and 0 <= paid <= 8 and paid == count:
            audit.update(optimizer_updates=paid, training_rows=paid * len(batch.labels))
        check_preceding()
        validate_update(result.report, collection_batch, initial, audit)
        assert result.candidate is not None
        return result

    try:
        smoke.run_frozen_rollout, smoke.run_continuous_correction_update = rollout, update
        summary = smoke.run_corrective_adaptation(
            owner,
            output_directory=stage / "adaptation",
            visual_observation=True,
            observation_projection=public_vector_projection(),
        )
        audit["adaptation"] = summary
        assert summary["complete"] is summary["source_state_exact"] is True, summary.get("error")
        check_preceding(require_update=True)
        retained = prior.read_json(stage / "adaptation" / "summary.json", 256 * 1024)
        assert exact(retained, summary), "retained pipeline summary changed"
        update_report = prior.read_json(stage / "adaptation" / "update.json", 256 * 1024)
        assert exact(update_report, audit["update_observed"]), "retained paid update changed"
        assert len(audit["rollouts"]) == 3 and all(row["qualified"] for row in audit["rollouts"])
    finally:
        smoke.run_frozen_rollout, smoke.run_continuous_correction_update = (
            original_rollout,
            original_update,
        )


def run_case(audit):
    owner, warm, new = saved.load_candidate(audit)
    initial = owner.snapshot_state()
    references = []
    for teacher, seed, name in ((warm, 17, "a-rollout.json"), (new, 19, "b-rollout.json")):
        raw = prior.read_json(BASELINE_STAGE / name, 4 * 1024**2)
        row = dict(seed=seed)
        saved.validate_rollout(raw, teacher, seed, initial.policy, 96, 2816, row)
        references.append(row)
    audit["reference_work"] = references
    audit["reference_rows"] = sum(row["steps"] for row in references)
    audit["reference_observation_values"] = audit["reference_rows"] * 2 * 789
    audit["reference_action_values"] = audit["reference_rows"] * 4
    run_adaptation(owner, warm, new, initial, audit)
    audit["primary"] = [
        dict(
            seed=row["seed"],
            **{
                key + "_delta": float(row[key]) - float(old[key])
                for key in ("sparse_return", "any_success", "final_success")
            },
        )
        for row, old in zip(audit["rollouts"][1:], references, strict=True)
    ]
    prior.same_state(initial, owner)
    audit.update(complete=True, final_full_source_exact=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert args.output.resolve() == stage / "policy-rollout.json"
    for name in ("policy-rollout.json", "rollout-audit.json", "adaptation"):
        if (stage / name).exists():
            raise FileExistsError(f"existing native evidence:{name}")
    audit: dict[str, Any] = dict(
        complete=False,
        python=sys.version,
        numpy=np.__version__,
        optimizer_updates=0,
        fit_calls=0,
        replay_rows=0,
        new_label_rows=0,
        guard_reads=0,
        probe_reads=0,
        final_reads=0,
        promotion_calls=0,
        readouts=[],
        update_attempted=False,
        hidden_sdk_constructor_reset_work_unmeasured=True,
    )
    started = time.monotonic()
    try:
        run_case(audit)
    except Exception as error:
        audit.update(
            complete=False,
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
    audit["elapsed_seconds"] = time.monotonic() - started
    try:
        prior.write_json(args.output, audit)
    except Exception as error:
        audit.update(complete=False, summary_write_error=f"{type(error).__name__}: {error}")
    prior.write_json(stage / "rollout-audit.json", audit)
    print(
        json.dumps(
            dict(
                complete=audit["complete"],
                error=audit.get("error"),
                elapsed_seconds=audit["elapsed_seconds"],
            )
        ),
        flush=True,
    )
    return 0 if audit["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
