"""One fixed A-only public21 control through the existing frozen actor rollout.

Restore accepted A memory, run shifted camera then original, never learn from B.
Protocol fixes comparisons/costs; a complete negative outcome is valid.
"""

import argparse
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import time
import traceback
from typing import Any

import numpy as np

from scripts import maniskill_continuous_smoke as smoke
from scripts.run_native_stream_demo import _read_teacher
from src.adapters.numpy_nearest_continuous_bc import (
    NearestContinuousBCPolicy,
    NearestContinuousBCSnapshot,
    NumpyNearestContinuousBCLearner,
)
from src.app.actor_shadow import StableActor
from src.core.continuous_demonstration import (
    continuous_training_pairs,
    copy_continuous_episode,
)
from src.core.observation_standardization import (
    ObservationStandardization,
    standardize_observations,
)
from src.core.pick_cube_camera_context import pick_cube_camera_context
from src.core.pick_cube_public_vectors import (
    public_vector_projection,
    public_vector_training_episode,
)
from src.core.pick_cube_rgb_features import pick_cube_rgb_recipe

prior = importlib.import_module("artifacts.runs.camera-context-return-20261019.native_case")
stage = Path(__file__).resolve().parent
WARM_PATH = prior.WARM_PATH
REFERENCE_PATH = prior.REFERENCE_PATH
ACCEPTED_STAGE = stage.parent / "camera-context-return-20261019"


def restore_source(warm, accepted, archive_path, audit):
    """Validate full accepted A memory before deriving its exact public prefix."""
    assert accepted["complete"] is True
    assert type(accepted["source_rows"]) is int and accepted["source_rows"] == 29
    assert type(accepted["source_publications"]) is int and accepted["source_publications"] == 1
    assert len(warm.transitions) == 29
    projected = public_vector_training_episode(
        warm, public_vector_projection(), source_recipe=pick_cube_rgb_recipe()
    )
    full_policy = accepted["policy"]
    assert prior.exact_json(full_policy["spec"], asdict(warm.spec))
    assert type(full_policy["max_prototypes"]) is int and full_policy["max_prototypes"] == 256
    assert full_policy["training_role"] == "train"
    record = full_policy["observation_standardization"]
    transform = ObservationStandardization(
        tuple(record["means"]), tuple(record["scales"]), record["fitted_rows"]
    )
    assert len(transform.means) == 789 and transform.fitted_rows == 29
    assert prior.exact_json(record, asdict(transform)), "accepted statistics changed type/schema"
    assert prior.exact_json(full_policy, asdict(NearestContinuousBCPolicy(warm.spec, transform))), (
        "accepted policy changed type/schema"
    )
    assert archive_path.stat().st_size <= 1024**2
    audit.update(archive_read_attempts=1, archive_file_bytes=archive_path.stat().st_size)
    with np.load(archive_path, allow_pickle=False) as archive:
        assert set(archive.files) == {
            "warm_features",
            "warm_actions",
            "candidate_features",
            "candidate_actions",
        }
        # Why: the archive also contains B memory, but this control never reads it.
        features = archive["warm_features"].copy()
        actions = archive["warm_actions"].copy()
    audit.update(archive_read_returns=1, archive_arrays_read=["warm_features", "warm_actions"])
    assert features.dtype == actions.dtype == np.float64
    assert features.shape == (29, 789) and actions.shape == (29, 4)
    assert np.isfinite(features).all() and np.isfinite(actions).all()
    raw_features, raw_actions = continuous_training_pairs(warm, role="train")
    audit.update(source_validation_attempts=1, source_validation_rows_upper_bound=29)
    normalized = standardize_observations(np.asarray(raw_features), transform, warm.spec)
    assert np.array_equal(features, normalized), "accepted full789 A prototypes changed"
    assert np.array_equal(actions, np.asarray(raw_actions)), "accepted A labels changed"
    audit.update(source_validation_returns=1, source_validation_values=29 * 789)
    prefix = ObservationStandardization(transform.means[:21], transform.scales[:21], 29)
    policy = NearestContinuousBCPolicy(projected.spec, prefix)
    snapshot = NearestContinuousBCSnapshot(policy, features[:, :21].copy(), actions, 1, 29)
    source = NumpyNearestContinuousBCLearner(policy)
    audit["restore_attempts"] = 1
    source.restore_state(snapshot)
    prior.same_state(snapshot, source.snapshot_state())
    audit.update(
        restore_returns=1,
        source_publications=1,
        source_rows=29,
        source_raw_observation_values=58 * 789,
        source_raw_action_values=29 * 4,
        archive_array_numeric_bytes=29 * 793 * 8,
        restored_numeric_bytes=29 * 25 * 8,
        statistics_numeric_bytes=21 * 16,
        policy=asdict(policy),
        full_source_exact=True,
        statistics_prefix_exact=True,
    )
    return source


def guard_owners(source, actor, initial, audit, phase):
    row = dict(phase=phase, source=False, actor=False)
    audit["guards"].append(row)
    prior.same_state(initial, source.snapshot_state())
    row["source"] = True
    tagged = actor.snapshot_state()
    assert tagged.actor_version == actor.version == "serving-0"
    prior.same_state(initial, tagged.state)
    row["actor"] = True


def record_rollout(raw, teacher, initial, audit, name, camera_context=None):
    episode = copy_continuous_episode(prior.episode_from_trace(raw, teacher, 17, camera_context))
    rows = len(episode.transitions)
    assert prior.exact_json(raw["learner_policy"], asdict(initial.policy)), "rollout policy changed"
    assert raw["projection_exact"] is True
    assert prior.exact_json(raw["observation_projection"], asdict(public_vector_projection()))
    expected_work = dict(
        observation_attempts=rows,
        observation_returns=rows,
        source_values_upper_bound=rows * 789,
        source_values_validated=rows * 789,
        projected_values=rows * 21,
        projected_numeric_bytes=rows * 168,
    )
    assert prior.exact_json(raw["projection_work"], expected_work)
    assert raw["frozen_state_exact"] is raw["original_owner_exact"] is True
    assert raw["policy"] == "frozen_stable_nearest_continuous_bc"
    assert raw["state_guard_scope"] == "actual_serving_actor_no_private_fork"
    assert raw["actor_version_exact"] is raw["actor_backend_exact"] is True
    assert raw["actor_prediction_version_exact"] is True
    assert raw["actor_prediction_versions"] == ["serving-0"] * rows
    for key, expected in (
        ("source_updates", 1),
        ("source_training_rows", 29),
        ("optimizer_updates", 0),
        ("prediction_attempts", rows),
        ("prediction_returns", rows),
        ("validated_prediction_rows", rows),
        ("validated_prediction_bytes", rows * 32),
        ("actor_prediction_attempts", rows),
        ("actor_prediction_returns", rows),
        ("actor_distance_candidate_upper_bound", rows * 29),
        ("actor_distance_candidates_completed", rows * 29),
        ("actor_distance_feature_upper_bound", rows * 29 * 21),
        ("actor_distance_feature_values_completed", rows * 29 * 21),
        ("nearest_prediction_attempts", 0),
        ("nearest_prediction_returns", 0),
        ("nearest_distance_candidate_upper_bound", 0),
        ("nearest_distance_candidates_completed", 0),
        ("nearest_distance_feature_upper_bound", 0),
        ("nearest_distance_feature_values_completed", 0),
    ):
        assert type(raw[key]) is int and raw[key] == expected, f"invalid {key}"
    assert raw["nearest_selected_indices"] == []
    for counters in (raw["work"], raw["visual_work"]):
        assert all(type(value) is int and value >= 0 for value in counters.values())
    visual = prior.visual_work(raw, rows)
    violations = sum(
        not low <= value <= high
        for row in episode.transitions
        for value, low, high in zip(
            row.action, episode.spec.lower_bounds, episode.spec.upper_bounds, strict=True
        )
    )
    assert violations == 0
    assert initial.training_examples == 29 and initial.policy.spec.observation_dim == 21
    audit["rollouts"][name] = dict(
        rows=rows,
        sparse_return=raw["sparse_return"],
        any_success=raw["any_success"],
        final_success=raw["final_success"],
        terminated=episode.transitions[-1].terminated,
        truncated=episode.transitions[-1].truncated,
        action_bound_violations=violations,
        teacher_transition_reconstruction_exact=episode.transitions == teacher.transitions,
        distance_count_source="derived_actual_actor",
        distance_candidates=rows * 29,
        distance_feature_values=rows * 29 * 21,
        prediction_bytes=rows * 32,
        projection_work=expected_work,
        visual_work=visual,
        work=raw["work"],
    )


def rollout(actor, teacher, initial, audit, name, camera_context=None):
    audit["runtime_attempts"] += 1
    outcome = smoke.run_frozen_rollout(
        stage / name,
        actor=actor,
        train_seed=17,
        visual_observation=True,
        camera_context=camera_context,
        observation_projection=public_vector_projection(),
    )
    audit["runtime_returns"] += 1
    raw = prior.read_trace(stage / name)
    assert prior.exact_json(raw, outcome.report), "returned/retained rollout evidence differs"
    record_rollout(raw, teacher, initial, audit, name, camera_context)
    return raw


def compare(public, reference):
    return {
        key: float(public[key]) - float(reference[key])
        for key in ("sparse_return", "any_success", "final_success")
    }


def run_case(output: Path, audit: dict[str, Any]) -> None:
    warm = _read_teacher(WARM_PATH, 17, visual_observation=True)
    accepted = prior.read_trace(ACCEPTED_STAGE / "rollout-audit.json")
    source = restore_source(warm, accepted, ACCEPTED_STAGE / "prototype-states.npz", audit)
    initial = source.snapshot_state()
    # Source restoration is complete before camera labels/comparison outcomes read.
    camera_teacher = prior.read_camera_teacher(ACCEPTED_STAGE / "teacher-b.json")
    camera = pick_cube_camera_context()
    audit["readonly_camera_teacher_rows"] = len(camera_teacher.transitions)
    audit["readonly_camera_teacher_observation_values"] = len(camera_teacher.transitions) * 2 * 789
    audit["readonly_camera_teacher_action_values"] = len(camera_teacher.transitions) * 4
    references = {}
    for name, path, teacher, binding in (
        ("rgb_warm_B", ACCEPTED_STAGE / "b-before.json", camera_teacher, camera),
        ("rgb_candidate_B", ACCEPTED_STAGE / "b-after.json", camera_teacher, camera),
        ("rgb_candidate_A", ACCEPTED_STAGE / "policy-rollout.json", warm, None),
        ("A_reference", REFERENCE_PATH, warm, None),
    ):
        raw = prior.read_trace(path)
        copy_continuous_episode(prior.episode_from_trace(raw, teacher, 17, binding))
        references[name] = raw
    reference_rows = sum(len(raw["episode"]["transitions"]) for raw in references.values())
    audit.update(
        readonly_reference_rows=reference_rows,
        readonly_reference_observation_values=reference_rows * 2 * 789,
        readonly_reference_action_values=reference_rows * 4,
    )
    actor = StableActor(source, version="serving-0")
    guard_owners(source, actor, initial, audit, "before_B")
    before = rollout(actor, camera_teacher, initial, audit, "b-before.json", camera)
    guard_owners(source, actor, initial, audit, "after_B")
    guard_owners(source, actor, initial, audit, "before_A_return")
    # Re-read preceding evidence before admitting another native episode.
    retained = prior.read_trace(stage / "b-before.json")
    assert prior.exact_json(retained, before), "preceding B trace was replaced"
    record_rollout(retained, camera_teacher, initial, audit, "b-before.json", camera)
    returned = rollout(actor, warm, initial, audit, output.name)
    guard_owners(source, actor, initial, audit, "after_A_return")
    audit["state_save_attempts"] = 1
    with (stage / "prototype-states.npz").open("xb") as handle:
        np.savez(
            handle, warm_features=initial.prototype_features, warm_actions=initial.prototype_actions
        )
    audit.update(state_save_returns=1, state_saved_numeric_bytes=29 * 25 * 8)
    audit["comparisons"] = dict(
        public_B_minus_rgb_warm_B=compare(before, references["rgb_warm_B"]),
        public_B_minus_rgb_candidate_B=compare(before, references["rgb_candidate_B"]),
        public_A_minus_rgb_candidate_A=compare(returned, references["rgb_candidate_A"]),
        A_reference_minus_public_A_retention_loss=compare(references["A_reference"], returned),
    )
    rows = sum(row["rows"] for row in audit["rollouts"].values())
    assert rows <= 100
    audit.update(
        complete=True,
        control_attempts=rows,
        known_control_physics_steps=rows * 5,
        visual_projections=rows + 2,
        raw_frame_input_bytes=(rows + 2) * 49152,
        returned_feature_values=(rows + 2) * 789,
        returned_feature_numeric_bytes=(rows + 2) * 6312,
        prediction_rows=rows,
        prediction_bytes=rows * 32,
        distance_candidates=rows * 29,
        distance_feature_values=rows * 29 * 21,
        normalization_calls=1 + rows,
        normalization_rows=29 + rows,
        normalization_feature_values=29 * 789 + rows * 21,
        source_and_actor_prototype_numeric_bytes=2 * 5800,
        source_and_actor_statistics_numeric_bytes=2 * 336,
    )


def new_audit():
    return dict(
        complete=False,
        runtime_attempts=0,
        runtime_returns=0,
        fit_attempts=0,
        append_attempts=0,
        optimizer_updates=0,
        new_teacher_calls=0,
        new_label_rows=0,
        replayed_training_rows=0,
        probe_file_reads=0,
        final_file_reads=0,
        promotion_calls=0,
        hidden_sdk_constructor_reset_work_unmeasured=True,
        guards=[],
        rollouts={},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert args.output.parent.resolve() == stage.resolve()
    assert args.output.name == "policy-rollout.json"
    for path in (args.output, stage / "b-before.json", stage / "prototype-states.npz"):
        if path.exists():
            raise FileExistsError(f"existing native evidence: {path.name}")
    audit, started = new_audit(), time.monotonic()
    with (stage / "rollout-audit.json").open("x", encoding="utf8") as handle:
        try:
            run_case(args.output, audit)
        except Exception as error:
            audit.update(
                complete=False,
                error=f"{type(error).__name__}: {error}",
                traceback=traceback.format_exc(),
            )
        finally:
            audit["elapsed_seconds"] = time.monotonic() - started
            json.dump(audit, handle, indent=2, allow_nan=False)
            handle.write("\n")
    assert (stage / "rollout-audit.json").stat().st_size <= 64 * 1024
    print(json.dumps({key: value for key, value in audit.items() if key != "policy"}), flush=True)
    return 0 if audit["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
