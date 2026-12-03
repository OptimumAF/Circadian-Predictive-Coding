"""Restore the accepted final public21 MLP and validate native TRAIN17 then19.

No retraining: existing typed snapshots, read-only residuals and frozen rollout.
"""

import argparse
from dataclasses import asdict
import importlib
from io import BytesIO
import json
import math
from pathlib import Path
import sys
import time
import traceback
from typing import Any
from zipfile import ZipFile

import numpy as np

from scripts import maniskill_continuous_smoke as smoke
from scripts.run_native_stream_demo import (
    _project_public_inputs,
    _read_teacher,
    _unique_visual_fields,
)
from src.adapters.continuous_learnability_demo import _same_state
from src.adapters.numpy_continuous_bc import (
    ContinuousBCPolicy,
    ContinuousBCSnapshot,
    NumpyContinuousBCLearner,
    _snapshot,
)
from src.core.continuous_demonstration import copy_continuous_episode
from src.core.observation_standardization import ObservationStandardization
from src.core.pick_cube_public_vectors import public_vector_projection

prior = importlib.import_module("artifacts.runs.public-vector-mlp-learnability-20261019.run_case")
trace = importlib.import_module("artifacts.runs.camera-context-return-20261019.native_case")
stage = Path(__file__).resolve().parent
ACCEPTED_STAGE = stage.parent / "public-vector-mlp-learnability-20261019"
BASELINE_STAGE = stage.parent / "visual-mlp-native-20261019"
WARM_PATH, NEW_PATH = prior.WARM_PATH, prior.NEW_PATH
AXIS_FIELDS = (
    "normalized_bias",
    "normalized_mae",
    "normalized_rmse",
    "normalized_half_mse",
    "maximum_absolute_normalized_error",
)


def read_json(path, cap):
    with path.open("rb") as handle:
        payload = handle.read(cap + 1)
    assert len(payload) <= cap, "bounded input receipt exceeds allowance"
    value = json.loads(payload, object_pairs_hook=_unique_visual_fields)
    json.dumps(value, allow_nan=False)
    return value


def same_state(expected, owner):
    observed = _snapshot(owner.snapshot_state(), expected.policy)
    assert _same_state(expected, observed), "complete public21 source state changed"


def read_arrays(path, audit):
    with path.open("rb") as handle:
        payload = handle.read(128 * 1024 + 1)
    assert len(payload) <= 128 * 1024
    shapes = ((21, 64), (64,), (64, 4), (4,))
    expected = {
        f"{group}_{index}": shape
        for group in ("parameters", "velocity")
        for index, shape in enumerate(shapes)
    }
    audit.update(archive_read_attempts=1, archive_file_bytes=len(payload))
    # Why: bound each NPY shape/body before np.load can allocate an array. Reuse
    # the same bounded owned bytes so path replacement cannot bypass preflight.
    with ZipFile(BytesIO(payload)) as archive:
        members = archive.infolist()
        assert len(members) == 8 and {row.filename for row in members} == {
            name + ".npy" for name in expected
        }
        assert sum(row.file_size for row in members) <= 32 * 1024
        for member in members:
            with archive.open(member) as handle:
                assert np.lib.format.read_magic(handle) == (1, 0)
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
                assert shape == expected[member.filename[:-4]] and fortran is False
                assert dtype == np.dtype("float64")
                assert handle.tell() + math.prod(shape) * 8 == member.file_size
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        assert set(archive.files) == set(expected)
        arrays = {name: archive[name].copy() for name in expected}
    assert all(value.dtype == np.float64 and np.isfinite(value).all() for value in arrays.values())
    audit.update(archive_read_returns=1, archive_array_values=3336, archive_numeric_bytes=26688)
    return arrays


def restore_candidate(record, archive_path, spec, audit):
    assert record["complete"] is True and record["sequence"]["complete"] is True
    sequence, saved = record["sequence"], record["state_archive"]
    raw = sequence["policy"]["observation_standardization"]
    statistics = ObservationStandardization(
        tuple(raw["means"]), tuple(raw["scales"]), raw["fitted_rows"]
    )
    assert statistics.fitted_rows == 29 and len(statistics.means) == 21
    policy = ContinuousBCPolicy(spec, observation_standardization=statistics)
    assert spec.observation_dim == 21 and prior.exact_json(sequence["policy"], asdict(policy))
    names = [f"{group}_{index}" for group in ("parameters", "velocity") for index in range(4)]
    for name, expected in dict(
        updates=24,
        training_examples=704,
        numeric_bytes=26688,
        save_attempts=1,
        save_returns=1,
        array_names=names,
    ).items():
        assert prior.exact_json(saved[name], expected), f"invalid saved state {name}"
    arrays = read_arrays(archive_path, audit)
    assert type(saved["file_bytes"]) is int and saved["file_bytes"] == audit["archive_file_bytes"]
    state = ContinuousBCSnapshot(
        policy,
        tuple(arrays[name] for name in names[:4]),
        tuple(arrays[name] for name in names[4:]),
        24,
        704,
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
    same_state(state, owner)
    audit.update(
        restore_roundtrip_exact=True,
        source_updates=24,
        source_training_rows=704,
        policy=asdict(policy),
    )
    return owner


def near(observed, expected):
    assert type(observed) in (int, float) and type(expected) in (int, float)
    assert math.isfinite(observed) and math.isfinite(expected)
    assert math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-10), "saved residual differs"


def verify_readouts(owner, warm, new, sequence, audit):
    initial = owner.snapshot_state()
    for name, episode in (("warm", warm), ("new", new)):
        same_state(initial, owner)
        row = dict(context=name, attempted=True, returned=False, passed=False)
        audit["readouts"].append(row)
        observed = asdict(
            owner.diagnose_training_episode(episode, ("all",) * len(episode.transitions))
        )
        row.update(returned=True, diagnostic=observed)
        same_state(initial, owner)
        expected = sequence["checkpoints"][-1]["contexts"][name]["residual"]
        for key, target in dict(
            prediction_calls=1,
            prediction_rows=len(episode.transitions),
            prediction_values=4 * len(episode.transitions),
            prediction_bytes=32 * len(episode.transitions),
        ).items():
            assert prior.exact_json(observed[key], target) and prior.exact_json(
                expected[key], target
            ), key
        for diagnostic in (observed, expected):
            overall = diagnostic["residuals"]["overall"]
            assert prior.exact_json(overall["rows"], len(episode.transitions))
            assert prior.exact_json(overall["active_axes"], 4)
            stages = diagnostic["residuals"]["stages"]
            assert len(stages) == 1 and stages[0]["label"] == "all"
            assert prior.exact_json(
                stages[0]["row_indices"], tuple(range(len(episode.transitions)))
            )
            assert prior.exact_json(stages[0]["summary"], overall)
        actual, previous = observed["residuals"]["overall"], expected["residuals"]["overall"]
        near(actual["normalized_half_mse"], previous["normalized_half_mse"])
        assert len(actual["axes"]) == len(previous["axes"]) == 4
        for axis, old in zip(actual["axes"], previous["axes"], strict=True):
            for key in ("index", "unit", "active"):
                assert prior.exact_json(axis[key], old[key])
            for key in AXIS_FIELDS:
                near(axis[key], old[key])
        row.update(passed=True, numeric_comparisons=21)
    audit.update(
        readout_numeric_comparisons=42,
        residual_calls=2,
        residual_rows=59,
        residual_prediction_values=236,
        residual_prediction_bytes=1888,
        residual_normalization_values=1239,
        residual_forward_dense_macs=94400,
    )


def load_candidate(audit):
    record = read_json(ACCEPTED_STAGE / "case.json", 512 * 1024)
    assert record["complete"] is True
    warm = _read_teacher(WARM_PATH, 17, visual_observation=True)
    new = _read_teacher(NEW_PATH, 19, visual_observation=True)
    assert len(warm.transitions) == 29 and len(new.transitions) == 30
    projected_warm, projected_new, projection = _project_public_inputs(warm, new)
    assert prior.exact_json(record["input_projection"], projection)
    prior.check_progress(record["sequence"], projected_warm, projected_new)
    for name, expected in dict(
        optimizer_updates=24,
        training_rows=704,
        unique_source_rows=59,
        repeated_training_rows=645,
        replay_budget_rows=0,
        fit_calls=1,
        fit_rows=29,
        fit_feature_values=609,
    ).items():
        assert prior.exact_json(record["sequence"]["work"][name], expected)
    audit.update(
        source_projection=projection, source_python=record["python"], source_numpy=record["numpy"]
    )
    owner = restore_candidate(
        record, ACCEPTED_STAGE / "final-state.npz", projected_warm.spec, audit
    )
    verify_readouts(owner, projected_warm, projected_new, record["sequence"], audit)
    return owner, warm, new


def validate_rollout(raw, teacher, seed, initial, audit_row):
    episode = copy_continuous_episode(trace.episode_from_trace(raw, teacher, seed))
    rows = len(episode.transitions)
    assert raw["projection_exact"] is True and raw["visual_recipe_exact"] is True
    assert raw["frozen_state_exact"] is raw["original_owner_exact"] is True
    assert prior.exact_json(raw["learner_policy"], asdict(initial.policy))
    assert prior.exact_json(raw["observation_projection"], asdict(public_vector_projection()))
    assert raw["policy"] == "frozen_continuous_bc"
    assert raw["state_guard_scope"] == "private_fork_and_original_learner"
    for name, expected in dict(
        source_updates=24,
        source_training_rows=704,
        optimizer_updates=0,
        prediction_attempts=rows,
        prediction_returns=rows,
        validated_prediction_rows=rows,
        validated_prediction_bytes=rows * 32,
    ).items():
        assert type(raw[name]) is int and raw[name] == expected, name
    expected_projection = dict(
        observation_attempts=rows,
        observation_returns=rows,
        source_values_upper_bound=rows * 789,
        source_values_validated=rows * 789,
        projected_values=rows * 21,
        projected_numeric_bytes=rows * 168,
    )
    assert prior.exact_json(raw["projection_work"], expected_projection)
    for counters in (raw["work"], raw["visual_work"]):
        assert all(type(value) is int and value >= 0 for value in counters.values())
    visual = trace.visual_work(raw, rows)
    assert all(-1 <= value <= 1 for row in episode.transitions for value in row.action)
    audit_row.update(
        qualified=True,
        steps=rows,
        sparse_return=raw["sparse_return"],
        any_success=raw["any_success"],
        final_success=raw["final_success"],
        terminated=episode.transitions[-1].terminated,
        truncated=episode.transitions[-1].truncated,
        action_bound_violations=0,
        projection_work=expected_projection,
        prediction_rows=rows,
        prediction_bytes=rows * 32,
        forward_dense_macs=rows * 1600,
        normalization_values=rows * 21,
        work=raw["work"],
        visual_work=visual,
        other_physical_constraints="unmeasured",
    )


def rollout(owner, teacher, seed, name, audit, *, initial=None):
    if initial is None:
        initial = owner.snapshot_state()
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
    same_state(initial, owner)
    row["state_exact"] = True
    raw = read_json(stage / name, 4 * 1024**2)
    assert prior.exact_json(raw, outcome.report), "returned/retained evidence differs"
    validate_rollout(raw, teacher, seed, initial, row)
    return raw


def run_case(audit):
    owner, warm, new = load_candidate(audit)
    initial = owner.snapshot_state()
    references = []
    for teacher, seed, name in ((warm, 17, "a-rollout.json"), (new, 19, "b-rollout.json")):
        raw = read_json(BASELINE_STAGE / name, 4 * 1024**2)
        copy_continuous_episode(trace.episode_from_trace(raw, teacher, seed))
        references.append(raw)
    reference_rows = sum(len(raw["episode"]["transitions"]) for raw in references)
    audit.update(
        reference_rows=reference_rows,
        reference_observation_values=2 * reference_rows * 789,
        reference_action_values=4 * reference_rows,
    )
    first = rollout(owner, warm, 17, "a-rollout.json", audit, initial=initial)
    same_state(initial, owner)
    retained = read_json(stage / "a-rollout.json", 4 * 1024**2)
    assert prior.exact_json(first, retained), "preceding trace changed before next controls"
    validate_rollout(retained, warm, 17, initial, audit["rollouts"][0])
    rollout(owner, new, 19, "b-rollout.json", audit, initial=initial)
    same_state(initial, owner)
    audit["primary"] = [
        {
            "seed": row["seed"],
            **{
                key + "_delta": float(row[key]) - float(old[key])
                for key in ("sparse_return", "any_success", "final_success")
            },
        }
        for row, old in zip(audit["rollouts"], references, strict=True)
    ]
    audit.update(complete=True, final_full_state_exact=True)


def write_json(path, value):
    payload = json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n"
    assert len(payload.encode("utf8")) <= 64 * 1024
    with path.open("x", encoding="utf8") as handle:
        handle.write(payload)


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
        write_json(args.output, audit)
    except Exception as error:
        audit.update(complete=False, summary_write_error=f"{type(error).__name__}: {error}")
    write_json(stage / "rollout-audit.json", audit)
    print(json.dumps({key: value for key, value in audit.items() if key != "policy"}), flush=True)
    return 0 if audit["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
