"""One fixed camera acquisition/return case on the existing actor/shadow stream.

No new simulator runner: compose the existing teacher, runtime and frozen smoke.
Source labels, clock, one charge and endpoints are fixed in PROTOCOL.md.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import numpy as np

from scripts import maniskill_continuous_smoke as smoke
from scripts import maniskill_task_teacher_smoke as teacher_cli
from scripts.run_native_stream_demo import (
    _check_visual_recipe,
    _read_teacher,
    _unique_visual_fields,
)
from src.adapters.numpy_continuous_bc import fit_training_standardization
from src.adapters.numpy_nearest_continuous_bc import (
    OBJECTIVE,
    NearestContinuousBCPolicy,
    NumpyNearestContinuousBCLearner,
    _snapshot as validate_snapshot,
)
from src.app.actor_shadow import ActorShadowRuntime
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.continuous_demonstration import (
    ContinuousActionSpec,
    ContinuousEpisode,
    ContinuousTransition,
    continuous_training_pairs,
)
from src.core.experience import (
    AppliedExperience,
    Experience,
    ExperiencePermissions,
    LabelArrival,
    LogicalClock,
)
from src.core.pick_cube_camera_context import (
    PickCubeCameraContext,
    pick_cube_camera_context,
    camera_context_recipe,
    validate_pick_cube_camera_context,
)
from src.infra.maniskill_continuous import ACTION_UNITS, ManiSkillWork, ManiSkillVisualWork
from src.infra.maniskill_task_teacher import TaskTeacherResult

stage = Path(__file__).resolve().parent
WARM_PATH = stage.parent / "pick-cube-rgb-features-20261019" / "teacher-visual.json"
REFERENCE_PATH = stage.parent / "pick-cube-rgb-features-20261019" / "policy-rollout.json"


def read_trace(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        payload = handle.read(4 * 1024**2 + 1)
    assert len(payload) <= 4 * 1024**2, "native receipt exceeds4MiB"
    return json.loads(payload, object_pairs_hook=_unique_visual_fields)


def exact_json(observed, expected) -> bool:
    return json.dumps(observed, sort_keys=True, allow_nan=False) == json.dumps(
        expected, sort_keys=True, allow_nan=False
    )


def check_camera_metadata(raw, camera_context) -> None:
    camera = validate_pick_cube_camera_context(camera_context)
    assert exact_json(raw["camera_context"], asdict(camera)), "camera context metadata changed"
    assert exact_json(raw["observation_recipe"], asdict(camera_context_recipe(camera))), (
        "camera recipe metadata changed"
    )
    assert type(raw["seed"]) is int and raw["seed"] == camera.seed
    assert type(raw["context"]) is str and raw["context"] == camera.context
    assert raw["role"] == "train" and type(raw["role"]) is str


def read_camera_teacher(path: Path) -> ContinuousEpisode:
    """Read only the one known camera allocation; never widen the old loader."""
    raw = read_trace(path)
    camera = pick_cube_camera_context()
    check_camera_metadata(raw, camera)
    assert raw["qualified"] is True and raw["error"] is None and raw["traceback"] is None
    assert raw["task"] == "PickCube-v1" and raw["controller"] == "pd_ee_delta_pos"
    value = raw["candidate_episode"]
    spec = ContinuousActionSpec(789, ACTION_UNITS, (-1.0,) * 4, (1.0,) * 4)
    assert exact_json(value["spec"], asdict(spec))
    episode = ContinuousEpisode(
        value["episode_id"],
        value["context"],
        value["role"],
        spec,
        tuple(
            ContinuousTransition(
                row["step"],
                tuple(row["observation"]),
                tuple(row["action"]),
                row["reward"],
                tuple(row["next_observation"]),
                row["terminated"],
                row["truncated"],
            )
            for row in value["transitions"]
        ),
    )
    rows = len(episode.transitions)
    assert 1 <= rows <= 50
    for field, expected in (
        ("creation_attempts", 1),
        ("geometry_attempts", rows),
        ("geometry_returns", rows),
        ("teacher_actions", rows),
    ):
        assert type(raw[field]) is int and raw[field] == expected
    expected_stages = (
        ["align"] * 8 + ["descend"] * 8 + ["grasp"] * 6 + ["lift"] * 18 + ["settle"] * 10
    )[:rows]
    assert raw["stages"] == expected_stages
    assert type(raw["optimizer_updates"]) is int and raw["optimizer_updates"] == 0
    for name in ("work", "visual_work"):
        assert type(raw[name]) is dict
        assert all(type(value) is int and value >= 0 for value in raw[name].values())
    visual_work(raw, rows)
    result = TaskTeacherResult(
        episode,
        raw["observed_success"],
        raw["final_success"],
        raw["creation_attempts"],
        raw["geometry_attempts"],
        raw["geometry_returns"],
        raw["teacher_actions"],
        tuple(raw["stages"]),
        ManiSkillWork(**raw["work"]),
        raw["error"],
        raw["traceback"],
        camera_context_recipe(camera),
        ManiSkillVisualWork(**raw["visual_work"]),
        raw["guard_seed"],
        raw["labels_arrived_at"],
        camera,
    )
    return result.training_episode()


def episode_from_trace(
    raw: dict[str, Any],
    teacher: ContinuousEpisode,
    seed: int,
    camera_context: PickCubeCameraContext | None = None,
):
    assert raw["complete"] is True and raw.get("error") is None
    assert raw["role"] == "train" and raw["seed"] == seed and type(raw["seed"]) is int
    assert raw["context"] == teacher.context
    if camera_context is None:
        assert "camera_context" not in raw
        _check_visual_recipe(raw["observation_recipe"])
    else:
        check_camera_metadata(raw, camera_context)
    assert raw["visual_recipe_exact"] is True
    value = raw["episode"]
    assert value["spec"] == json.loads(json.dumps(asdict(teacher.spec)))
    episode = ContinuousEpisode(
        value["episode_id"],
        value["context"],
        value["role"],
        teacher.spec,
        tuple(
            ContinuousTransition(
                row["step"],
                tuple(row["observation"]),
                tuple(row["action"]),
                row["reward"],
                tuple(row["next_observation"]),
                row["terminated"],
                row["truncated"],
            )
            for row in value["transitions"]
        ),
    )
    assert episode.role == "train" and episode.context == teacher.context
    assert episode.episode_id == f"pick-cube-smoke-{seed}"
    assert 1 <= len(episode.transitions) <= 50
    assert episode.transitions[0].observation == teacher.transitions[0].observation
    assert all(row.reward in (0, 1) for row in episode.transitions)
    assert raw["sparse_return"] == sum(row.reward for row in episode.transitions)
    assert raw["any_success"] is any(row.reward == 1 for row in episode.transitions)
    assert raw["final_success"] is (episode.transitions[-1].reward == 1)
    return episode


def visual_work(raw: dict[str, Any], rows: int) -> dict[str, Any]:
    work, visual = raw["work"], raw["visual_work"]
    assert work["step_attempts"] == work["completed_steps"] == rows
    assert work["completed_control_physics_steps"] == 5 * rows
    assert work["possible_failed_physics_steps"] == 0
    assert visual["observation_attempts"] == visual["observation_returns"] == rows + 1
    assert (
        visual["input_frame_bytes_upper_bound"]
        == visual["returned_frame_bytes"]
        == (rows + 1) * 49152
    )
    assert (
        visual["feature_values_upper_bound"]
        == visual["returned_feature_values"]
        == (rows + 1) * 789
    )
    assert visual["returned_feature_numeric_bytes"] == (rows + 1) * 6312
    assert visual["current_owned_frame_bytes"] == 49152
    assert visual["frame_export_copies"] == visual["frame_export_bytes"] == 0
    return visual


def same_state(expected, observed) -> None:
    # Equality alone would accept bool counters or equal-valued float32 arrays.
    validate_snapshot(observed, expected.policy)
    assert smoke._same_state(expected, observed), "full learner state changed"


def guard_owners(source, runtime, initial, candidate, audit, phase) -> None:
    row = dict(phase=phase, source=False, actor=False, candidate=False)
    audit["guards"].append(row)
    if "applied" in audit:
        observed = [asdict(receipt) for receipt in runtime.applied_updates]
        receipt_exact = exact_json(observed, [audit["applied"]])
        row["receipt_exact"] = receipt_exact
        if not receipt_exact:
            row["observed_applied"] = observed
        assert receipt_exact, "preceding append receipt changed"
    same_state(initial, source.snapshot_state())
    row["source"] = True
    tagged = runtime.actor.snapshot_state()
    assert tagged.actor_version == runtime.actor.version == "serving-0"
    same_state(initial, tagged.state)
    row["actor"] = True
    same_state(candidate, runtime.candidate_snapshot().state)
    row["candidate"] = True


def rollout(owner, teacher, seed, name, audit, *, actor=False, camera_context=None):
    """Run the actual serving owner or an owned candidate readout, never promote."""
    before = owner.snapshot_state().state if actor else owner.snapshot_state()
    audit["runtime_attempts"] += 1
    sys.argv = ["frozen", "--visual-observation", "--output", str(stage / name)]
    if camera_context is not None:
        sys.argv.append("--camera-drift")
    options = {"camera_context": camera_context} if camera_context is not None else {}
    code = (
        smoke.main(actor=owner, train_seed=seed, **options)
        if actor
        else smoke.main(learner=owner, train_seed=seed, **options)
    )
    audit["runtime_returns"] += 1
    same_state(before, owner.snapshot_state().state if actor else owner.snapshot_state())
    raw = read_trace(stage / name)
    assert code == 0, "native runtime did not complete"
    episode = episode_from_trace(raw, teacher, seed, camera_context)
    rows, prototypes = len(episode.transitions), before.training_examples
    assert raw["frozen_state_exact"] is raw["original_owner_exact"] is True
    assert raw["source_updates"] == before.completed_updates
    assert raw["source_training_rows"] == prototypes
    assert raw["prediction_attempts"] == raw["prediction_returns"] == rows
    assert (
        raw["validated_prediction_rows"] == rows and raw["validated_prediction_bytes"] == 32 * rows
    )
    assert raw["optimizer_updates"] == 0
    if actor:
        assert raw["policy"] == "frozen_stable_nearest_continuous_bc"
        assert raw["state_guard_scope"] == "actual_serving_actor_no_private_fork"
        assert raw["actor_version_exact"] is raw["actor_backend_exact"] is True
        assert raw["actor_prediction_version_exact"] is True
        assert raw["actor_prediction_versions"] == ["serving-0"] * rows
        assert raw["actor_prediction_attempts"] == raw["actor_prediction_returns"] == rows
        prefix = "actor"
        assert raw["nearest_prediction_attempts"] == raw["nearest_prediction_returns"] == 0
        assert raw["nearest_selected_indices"] == []
        assert all(
            raw[key] == 0
            for key in (
                "nearest_distance_candidate_upper_bound",
                "nearest_distance_candidates_completed",
                "nearest_distance_feature_upper_bound",
                "nearest_distance_feature_values_completed",
            )
        )
    else:
        prefix = "nearest"
        assert raw["nearest_prediction_attempts"] == raw["nearest_prediction_returns"] == rows
        assert len(raw["nearest_selected_indices"]) == rows
        for row, index in zip(episode.transitions, raw["nearest_selected_indices"], strict=True):
            assert type(index) is int and 0 <= index < prototypes, "invalid nearest index"
            assert list(row.action) == before.prototype_actions[index].tolist()
    assert (
        raw[prefix + "_distance_candidate_upper_bound"]
        == raw[prefix + "_distance_candidates_completed"]
        == rows * prototypes
    )
    assert (
        raw[prefix + "_distance_feature_upper_bound"]
        == raw[prefix + "_distance_feature_values_completed"]
        == rows * prototypes * 789
    )
    audit["rollouts"][name] = dict(
        seed=seed,
        context=teacher.context,
        camera_context=asdict(camera_context) if camera_context is not None else None,
        rows=rows,
        sparse_return=raw["sparse_return"],
        any_success=raw["any_success"],
        final_success=raw["final_success"],
        terminated=episode.transitions[-1].terminated,
        truncated=episode.transitions[-1].truncated,
        actual_serving_actor=actor,
        initial_teacher_observation_exact=True,
        owner_full_state_exact=True,
        distance_count_source="derived_actual_actor" if actor else "returned_nearest_report",
        distance_candidates=rows * prototypes,
        distance_feature_values=rows * prototypes * 789,
        prediction_bytes=32 * rows,
        visual_work=visual_work(raw, rows),
        work=raw["work"],
        teacher_transition_reconstruction_exact=episode.transitions == teacher.transitions,
        elapsed_seconds=raw["elapsed_seconds"],
    )
    return raw


def run_case(output: Path, audit: dict[str, Any]) -> None:
    warm = _read_teacher(WARM_PATH, 17, visual_observation=True)
    assert len(warm.transitions) == 29
    reference = read_trace(REFERENCE_PATH)
    episode_from_trace(reference, warm, 17)
    assert reference["sparse_return"] == 1 and reference["final_success"] is True
    audit["warm_source"] = str(WARM_PATH)
    audit["reference_source"] = str(REFERENCE_PATH)
    camera = pick_cube_camera_context()
    # Qualification precedes ALL fitting and runtime creation, even on failure.
    sys.argv = [
        "teacher",
        "--visual-observation",
        "--train-seed",
        "17",
        "--camera-drift",
        "--output",
        str(stage / "teacher-b.json"),
    ]
    audit["teacher_attempts"] = 1
    code = teacher_cli.main()
    audit["teacher_returns"] = 1
    teacher_raw = read_trace(stage / "teacher-b.json")
    audit["teacher_qualified"] = teacher_raw["qualified"]
    audit["teacher_error"] = teacher_raw.get("error")
    assert code == 0 and teacher_raw["qualified"] is True, "B teacher did not qualify"
    new = read_camera_teacher(stage / "teacher-b.json")
    assert warm.spec == new.spec
    n = len(new.transitions)
    audit["teacher_visual_work"] = visual_work(teacher_raw, n)
    before, after = warm.transitions[0].observation, new.transitions[0].observation
    assert before[:21] == after[:21], "same physical reset prefix changed"
    differences = [abs(a - b) for a, b in zip(before[21:], after[21:], strict=True)]
    audit["initial_camera_effect"] = dict(
        physical_prefix_exact=True,
        differing_rgb_coordinates=sum(value != 0.0 for value in differences),
        rgb_mean_absolute_change=sum(differences) / 768,
        rgb_max_absolute_change=max(differences),
    )
    assert any(differences), "declared camera displacement produced no encoded RGB difference"
    audit.update(fit_attempts=1, fit_row_upper_bound=29, fit_feature_value_upper_bound=29 * 789)
    fit_started = time.monotonic()
    statistics = fit_training_standardization(warm)
    audit.update(
        fit_returns=1,
        fit_rows=29,
        fit_feature_values=29 * 789,
        fit_numeric_bytes=12624,
        fit_elapsed_seconds=time.monotonic() - fit_started,
    )
    source = NumpyNearestContinuousBCLearner(NearestContinuousBCPolicy(warm.spec, statistics))
    audit.update(warm_append_attempts=1, warm_append_row_upper_bound=29)
    append_started = time.monotonic()
    diagnostic = source.train_episode(warm)
    audit.update(
        warm_append_returns=1,
        warm_append_rows=29,
        warm_append_elapsed_seconds=time.monotonic() - append_started,
    )
    assert diagnostic.definition == OBJECTIVE and diagnostic.value == 29
    initial = source.snapshot_state()
    validate_snapshot(initial, initial.policy)
    assert initial.completed_updates == 1 and initial.training_examples == 29
    audit["policy"] = asdict(initial.policy)
    clock = LogicalClock()
    budget = ToyBudgetSession(ToyExecutionBudget(max_training_updates=1), time.monotonic)
    runtime = ActorShadowRuntime(
        source,
        actor_version="serving-0",
        candidate_version="candidate-0",
        clock=clock,
        budget=budget,
        max_experiences=1,
        max_consolidations=0,
    )
    guard_owners(source, runtime, initial, initial, audit, "before_baseline")
    assert clock.now() == budget.updates_completed == 0
    pre = rollout(runtime.actor, new, 17, "b-before.json", audit, actor=True, camera_context=camera)
    guard_owners(source, runtime, initial, initial, audit, "after_baseline_before_labels")
    assert clock.now() == budget.updates_completed == 0
    features, targets = continuous_training_pairs(new, role="train")
    runtime.record_experience(
        Experience(
            "camera-B-pairs",
            new.episode_id,
            0,
            "serving-0",
            np.asarray(features, dtype=np.float64),
            "train",
            ExperiencePermissions(training=True),
        )
    )
    for tick in (0, 1):
        clock.advance_to(tick)
        assert runtime.train_ready(max_updates=1) == () and budget.updates_completed == 0
        guard_owners(source, runtime, initial, initial, audit, f"withheld_tick{tick}")
        audit["events"].append(dict(tick=tick, candidate_rows=29, budget_updates=0, applied=0))
    clock.advance_to(2)
    runtime.record_label(
        LabelArrival(
            "camera-B-label",
            "camera-B-pairs",
            new.episode_id,
            2,
            "serving-0",
            np.asarray(targets, dtype=np.float64),
        )
    )
    audit.update(runtime_append_attempts=1, runtime_append_row_upper_bound=n)
    update_started = time.monotonic()
    applied: tuple[AppliedExperience, ...] = ()
    try:
        applied = runtime.train_ready(max_updates=1)
    finally:
        audit["paid_updates_after_return"] = budget.updates_completed
        audit["paid_replay_rows_after_return"] = budget.replay_examples_completed
        audit.update(
            runtime_append_returns=len(applied),
            runtime_append_elapsed_seconds=time.monotonic() - update_started,
        )
        audit["returned_applied"] = [asdict(row) for row in applied]
        try:
            audit["retained_applied"] = [asdict(row) for row in runtime.applied_updates]
        except Exception as error:
            audit["receipt_read_error"] = f"{type(error).__name__}: {error}"
    assert len(applied) == budget.updates_completed == 1
    assert applied[0].observed_at == 0 and applied[0].arrived_at == applied[0].applied_at == 2
    assert applied[0].diagnostic.definition == OBJECTIVE and applied[0].diagnostic.value == n
    assert applied == runtime.applied_updates
    assert applied[0].sample_id == "camera-B-pairs" and applied[0].event_id == "camera-B-label"
    assert applied[0].episode_id == new.episode_id
    assert applied[0].actor_version == "serving-0" and applied[0].learner_version == "candidate-0"
    assert type(applied[0].update_number) is int and applied[0].update_number == 1
    expected_receipt = dict(
        sample_id="camera-B-pairs",
        episode_id=new.episode_id,
        event_id="camera-B-label",
        actor_version="serving-0",
        learner_version="candidate-0",
        observed_at=0,
        arrived_at=2,
        applied_at=2,
        update_number=1,
        diagnostic=dict(definition=OBJECTIVE, value=n),
    )
    assert exact_json(asdict(applied[0]), expected_receipt), "returned append receipt changed"
    final = runtime.candidate_snapshot().state
    audit["events"].append(
        dict(tick=2, candidate_rows=final.training_examples, budget_updates=1, applied=1)
    )
    audit["applied"] = asdict(applied[0])
    assert final.completed_updates == 2 and final.training_examples == 29 + n <= 79
    assert final.policy == initial.policy
    assert np.array_equal(final.prototype_features[:29], initial.prototype_features)
    assert np.array_equal(final.prototype_actions[:29], initial.prototype_actions)
    guard_owners(source, runtime, initial, final, audit, "before_empty_poll")
    assert runtime.train_ready(max_updates=1) == () and budget.updates_completed == 1
    guard_owners(source, runtime, initial, final, audit, "after_empty_poll")
    audit.update(a_prefix_exact=True, frozen_a_statistics_exact=True, permanent_update_charge=1)
    audit["state_save_attempts"] = 1
    with (stage / "prototype-states.npz").open("xb") as handle:
        np.savez(
            handle,
            warm_features=initial.prototype_features,
            warm_actions=initial.prototype_actions,
            candidate_features=final.prototype_features,
            candidate_actions=final.prototype_actions,
        )
    audit["state_save_returns"] = 1
    assert (stage / "prototype-states.npz").stat().st_size <= 1024**2
    model = NumpyNearestContinuousBCLearner(initial.policy)
    model.restore_state(final)
    post = rollout(model, new, 17, "b-after.json", audit, camera_context=camera)
    guard_owners(source, runtime, initial, final, audit, "after_candidate_B")
    returned = rollout(model, warm, 17, output.name, audit)
    guard_owners(source, runtime, initial, final, audit, "after_candidate_A_return")
    same_state(final, model.snapshot_state())
    metrics = ("sparse_return", "any_success", "final_success")
    audit["b_after_minus_before"] = {key: float(post[key]) - float(pre[key]) for key in metrics}
    audit["a_reference_minus_return_retention_loss"] = {
        key: float(reference[key]) - float(returned[key]) for key in metrics
    }
    rollouts = list(audit["rollouts"].values())
    controls = n + sum(row["rows"] for row in rollouts)
    projections = n + 1 + sum(row["rows"] + 1 for row in rollouts)
    assert controls <= 200
    queries = sum(row["rows"] for row in rollouts)
    audit.update(
        complete=True,
        source_publications=1,
        source_rows=29,
        candidate_publications=2,
        candidate_rows=29 + n,
        control_attempts=controls,
        known_control_physics_steps=controls * 5,
        visual_projections=projections,
        raw_frame_input_bytes=projections * 49152,
        returned_feature_values=projections * 789,
        returned_feature_numeric_bytes=projections * 6312,
        source_rows_ingested=29 + n,
        normalization_calls=2 + queries,
        normalization_rows=29 + n + queries,
        prediction_rows=queries,
        prediction_bytes=queries * 32,
        distance_candidates=sum(row["distance_candidates"] for row in rollouts),
        distance_feature_values=sum(row["distance_feature_values"] for row in rollouts),
        warm_prototype_numeric_bytes=29 * 793 * 8,
        candidate_prototype_numeric_bytes=(29 + n) * 793 * 8,
        prototype_growth_numeric_bytes=n * 793 * 8,
        inbox_numeric_bytes=n * 793 * 8,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert args.output.parent.resolve() == stage.resolve(), "output must remain in this stage"
    assert args.output.name == "policy-rollout.json", "output must use the fixed primary receipt"
    for path in (
        args.output,
        stage / "teacher-b.json",
        stage / "b-before.json",
        stage / "b-after.json",
        stage / "prototype-states.npz",
    ):
        if path.exists():
            raise FileExistsError(f"existing native evidence: {path.name}")
    audit: dict[str, Any] = dict(
        complete=False,
        teacher_attempts=0,
        teacher_returns=0,
        fit_attempts=0,
        fit_returns=0,
        warm_append_attempts=0,
        warm_append_returns=0,
        runtime_append_attempts=0,
        runtime_append_returns=0,
        runtime_attempts=0,
        runtime_returns=0,
        state_save_attempts=0,
        state_save_returns=0,
        optimizer_updates=0,
        replayed_training_rows=0,
        probe_file_reads=0,
        final_file_reads=0,
        promotion_calls=0,
        hidden_sdk_constructor_reset_work_unmeasured=True,
        guards=[],
        events=[],
        rollouts={},
    )
    previous, started = sys.argv, time.monotonic()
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
            sys.argv = previous
            audit["elapsed_seconds"] = time.monotonic() - started
            json.dump(audit, handle, indent=2, allow_nan=False)
            handle.write("\n")
    assert (stage / "rollout-audit.json").stat().st_size <= 64 * 1024
    print(json.dumps({key: value for key, value in audit.items() if key != "policy"}), flush=True)
    return 0 if audit["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
