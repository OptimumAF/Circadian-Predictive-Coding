"""Restore saved p32 state and test native utility without retraining."""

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
from scripts.run_native_stream_demo import _project_public_inputs, _read_teacher
from src.adapters.numpy_continuous_bc import (
    ContinuousBCSnapshot,
    NumpyContinuousBCLearner,
    _snapshot,
)
from src.core.continuous_demonstration import copy_continuous_episode
from src.core.pick_cube_public_vectors import public_vector_projection

prior = importlib.import_module("artifacts.runs.public-vector-mlp-native-20261019.native_case")
depth = importlib.import_module("artifacts.runs.public-vector-mlp-depth-20261019.run_case")
stage = Path(__file__).resolve().parent
ACCEPTED_STAGE = stage.parent / "public-vector-mlp-depth-20261019"
BASELINE_STAGE = stage.parent / "public-vector-mlp-native-20261019"
WARM_PATH, NEW_PATH = prior.WARM_PATH, prior.NEW_PATH


def restore_candidate(record, archive_path, spec, audit):
    sequence, saved = record["sequence"], record["state_archive"]
    assert record["complete"] is sequence["complete"] is True
    policy = depth.policy_from(sequence, spec)
    rows = sequence["checkpoints"][-1]["training_examples"]
    assert type(rows) is int and rows > 0
    names = [f"{group}_{index}" for group in ("parameters", "velocity") for index in range(4)]
    for name, expected in dict(
        updates=96,
        training_examples=rows,
        numeric_bytes=26688,
        save_attempts=1,
        save_returns=1,
        array_names=names,
    ).items():
        assert depth.exact_json(saved[name], expected), f"invalid saved state {name}"
    arrays = prior.read_arrays(archive_path, audit)
    assert type(saved["file_bytes"]) is int and saved["file_bytes"] == audit["archive_file_bytes"]
    state = ContinuousBCSnapshot(
        policy,
        tuple(arrays[name] for name in names[:4]),
        tuple(arrays[name] for name in names[4:]),
        96,
        rows,
    )
    _snapshot(state, policy)
    audit.update(
        constructor_attempts=1,
        constructor_template_parameter_values=1668,
        constructor_template_velocity_values=1668,
    )
    owner = NumpyContinuousBCLearner(policy)
    audit["constructor_returns"] = 1
    audit["restore_attempts"] = 1
    owner.restore_state(state)
    audit["restore_returns"] = 1
    prior.same_state(state, owner)
    audit.update(
        restore_roundtrip_exact=True,
        source_updates=96,
        source_training_rows=rows,
        policy=asdict(policy),
    )
    return owner


def load_candidate(audit):
    record = prior.read_json(ACCEPTED_STAGE / "case.json", 512 * 1024)
    assert record["complete"] is True
    for name in (
        "baseline_new_optimizer_updates",
        "simulator_calls",
        "guard_reads",
        "probe_reads",
        "final_reads",
        "promotion_calls",
    ):
        assert type(record[name]) is int and record[name] == 0
    warm = _read_teacher(WARM_PATH, 17, visual_observation=True)
    new = _read_teacher(NEW_PATH, 19, visual_observation=True)
    assert len(warm.transitions) == 29 and len(new.transitions) == 30
    projected_warm, projected_new, projection = _project_public_inputs(warm, new)
    assert depth.exact_json(record["input_projection"], projection)
    depth.verify_pair(record["sequence"], record["baseline"], projected_warm, projected_new)
    assert depth.exact_json(
        record["sequence"]["policy"]["observation_standardization"]["fitted_rows"], 29
    )
    for name, expected in dict(
        optimizer_updates=96,
        training_rows=2816,
        unique_source_rows=59,
        repeated_training_rows=2757,
        replay_budget_rows=0,
        fit_calls=1,
        fit_rows=29,
        fit_feature_values=609,
    ).items():
        assert depth.exact_json(record["sequence"]["work"][name], expected), name
    audit.update(
        source_projection=projection, source_python=record["python"], source_numpy=record["numpy"]
    )
    owner = restore_candidate(
        record, ACCEPTED_STAGE / "final-state.npz", projected_warm.spec, audit
    )
    prior.verify_readouts(owner, projected_warm, projected_new, record["sequence"], audit)
    return owner, warm, new


def validate_rollout(raw, teacher, seed, policy, updates, training_rows, audit_row):
    """Bind explicit current/reference counters; never rewrite observed evidence."""
    assert type(updates) is type(training_rows) is int and updates > 0 and training_rows > 0
    episode = copy_continuous_episode(prior.trace.episode_from_trace(raw, teacher, seed))
    assert type(raw["sparse_return"]) in (int, float) and math.isfinite(raw["sparse_return"])
    rows = len(episode.transitions)
    assert raw["projection_exact"] is raw["visual_recipe_exact"] is True
    assert raw["frozen_state_exact"] is raw["original_owner_exact"] is True
    assert depth.exact_json(raw["learner_policy"], asdict(policy))
    assert depth.exact_json(raw["observation_projection"], asdict(public_vector_projection()))
    assert raw["policy"] == "frozen_continuous_bc"
    assert raw["state_guard_scope"] == "private_fork_and_original_learner"
    for name, expected in dict(
        source_updates=updates,
        source_training_rows=training_rows,
        optimizer_updates=0,
        prediction_attempts=rows,
        prediction_returns=rows,
        validated_prediction_rows=rows,
        validated_prediction_bytes=rows * 32,
    ).items():
        assert type(raw[name]) is int and raw[name] == expected, name
    projection = dict(
        observation_attempts=rows,
        observation_returns=rows,
        source_values_upper_bound=rows * 789,
        source_values_validated=rows * 789,
        projected_values=rows * 21,
        projected_numeric_bytes=rows * 168,
    )
    assert depth.exact_json(raw["projection_work"], projection)
    for counters in (raw["work"], raw["visual_work"]):
        assert all(type(value) is int and value >= 0 for value in counters.values())
    visual = prior.trace.visual_work(raw, rows)
    assert all(-1 <= value <= 1 for row in episode.transitions for value in row.action)
    audit_row.update(
        qualified=True,
        source_updates=updates,
        source_training_rows=training_rows,
        steps=rows,
        sparse_return=raw["sparse_return"],
        any_success=raw["any_success"],
        final_success=raw["final_success"],
        terminated=episode.transitions[-1].terminated,
        truncated=episode.transitions[-1].truncated,
        action_bound_violations=0,
        projection_work=projection,
        prediction_rows=rows,
        prediction_bytes=rows * 32,
        forward_dense_macs=rows * 1600,
        normalization_values=rows * 21,
        work=raw["work"],
        visual_work=visual,
        other_physical_constraints="unmeasured",
    )


def rollout(owner, teacher, seed, name, audit, *, initial):
    row = dict(seed=seed, attempted=True, returned=False, state_exact=False, qualified=False)
    audit["rollouts"].append(row)
    outcome = smoke.run_frozen_rollout(
        stage / name,
        learner=owner,
        train_seed=seed,
        visual_observation=True,
        observation_projection=public_vector_projection(),
    )
    row["returned"] = True
    prior.same_state(initial, owner)
    row["state_exact"] = True
    raw = prior.read_json(stage / name, 4 * 1024**2)
    assert depth.exact_json(raw, outcome.report), "returned/retained evidence differs"
    validate_rollout(
        raw,
        teacher,
        seed,
        initial.policy,
        initial.completed_updates,
        initial.training_examples,
        row,
    )
    return raw


def run_case(audit):
    owner, warm, new = load_candidate(audit)
    initial = owner.snapshot_state()
    references = []
    reference_work = []
    for teacher, seed, name in ((warm, 17, "a-rollout.json"), (new, 19, "b-rollout.json")):
        raw = prior.read_json(BASELINE_STAGE / name, 4 * 1024**2)
        row = dict(seed=seed)
        validate_rollout(raw, teacher, seed, initial.policy, 24, 704, row)
        references.append(raw)
        reference_work.append(row)
    reference_rows = sum(row["steps"] for row in reference_work)
    audit.update(
        reference_rows=reference_rows,
        reference_observation_values=2 * reference_rows * 789,
        reference_action_values=4 * reference_rows,
        reference_work=reference_work,
    )
    first = rollout(owner, warm, 17, "a-rollout.json", audit, initial=initial)
    prior.same_state(initial, owner)
    retained = prior.read_json(stage / "a-rollout.json", 4 * 1024**2)
    assert depth.exact_json(first, retained), "preceding trace changed before next controls"
    validate_rollout(
        retained,
        warm,
        17,
        initial.policy,
        initial.completed_updates,
        initial.training_examples,
        audit["rollouts"][0],
    )
    rollout(owner, new, 19, "b-rollout.json", audit, initial=initial)
    prior.same_state(initial, owner)
    audit["primary"] = [
        dict(
            seed=row["seed"],
            **{
                key + "_delta": float(row[key]) - float(old[key])
                for key in ("sparse_return", "any_success", "final_success")
            },
        )
        for row, old in zip(audit["rollouts"], references, strict=True)
    ]
    audit.update(complete=True, final_full_state_exact=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert args.output.resolve() == stage / "policy-rollout.json"
    for name in ("policy-rollout.json", "rollout-audit.json", "a-rollout.json", "b-rollout.json"):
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
        hidden_sdk_constructor_reset_work_unmeasured=True,
        readouts=[],
        rollouts=[],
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
    print(json.dumps({key: value for key, value in audit.items() if key != "policy"}), flush=True)
    return 0 if audit["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
