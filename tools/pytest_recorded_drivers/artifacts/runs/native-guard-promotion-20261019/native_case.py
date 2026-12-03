"""One frozen fresh-reset guard evaluation and conditional actual publication.

Compose accepted teacher/runtime/evaluator/controller/smoke APIs. No fitting,
training, final/probe access, seed search or new simulator runner lives here.
"""

import argparse
from dataclasses import asdict
from hashlib import sha256
import importlib
import json
from pathlib import Path
import pickle
import sys
import time
import traceback
from typing import Any

import numpy as np

from scripts import maniskill_continuous_smoke as smoke
from scripts import maniskill_task_teacher_smoke as teacher_cli
from scripts.run_native_stream_demo import _read_teacher
from src.adapters.promotable_robot_binding import bind_promotable_robot
from src.core.observation_standardization import standardize_observations
from src.adapters.numpy_nearest_continuous_bc import (
    NearestContinuousBCPolicy,
    NearestContinuousBCSnapshot,
    NumpyNearestContinuousBCLearner,
    _snapshot as validate_snapshot,
)
from src.app.actor_shadow import ActorShadowRuntime
from src.app.promotion_guard_evaluation import PromotionGuardEvaluator
from src.app.serving_promotion import PromotableActor, PromotionRejected, ServingPromotionController
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.continuous_demonstration import (
    ContinuousActionSpec,
    ContinuousEpisode,
    ContinuousTransition,
    copy_continuous_episode,
)
from src.core.experience import LogicalClock
from src.core.observation_standardization import ObservationStandardization
from src.core.promotion_guard import GuardBatch, PromotionPolicy
from src.core.serving_ports import ServingConfiguration
from src.infra.maniskill_task_teacher import TaskTeacherResult
from src.infra.maniskill_continuous import TASK_ID, CONTROL_MODE
from src.core.pick_cube_rgb_features import pick_cube_rgb_recipe

prior = importlib.import_module("artifacts.runs.visual-context-return-20261019.native_case")
stage = Path(__file__).resolve().parent
PRIOR_STAGE = stage.parent / "visual-context-return-20261019"
WARM_PATH = stage.parent / "pick-cube-rgb-features-20261019" / "teacher-visual.json"
POLICY = PromotionPolicy(
    "pick_cube_guard_negative_mse_v1",
    "nearest_numeric_payload_v1",
    -0.25,
    0.01,
    0.02,
    0.1,
    512 * 1024,
    ("bounded",),
)
OUTPUTS = (
    "policy-rollout.json",
    "teacher31.json",
    "teacher37.json",
    "guard-report.json",
    "b-serving.json",
    "a-serving.json",
    "rollout-audit.json",
)


def write_json(path: Path, value: Any, bound: int) -> None:
    encoded = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if len(encoded.encode("utf8")) > bound:
        raise ValueError(f"{path.name} exceeds frozen output bound")
    with path.open("x", encoding="utf8") as handle:
        handle.write(encoded)


def exact_count(value, expected):
    assert type(value) is int and value == expected, "prior/receipt counter has wrong type or value"


def load_models(audit):
    """Read only the accepted fixed models; restoration is not new training."""
    audit_path, npz_path = PRIOR_STAGE / "rollout-audit.json", PRIOR_STAGE / "prototype-states.npz"
    assert audit_path.stat().st_size <= 64 * 1024 and npz_path.stat().st_size <= 1024**2
    old = prior.read_trace(audit_path)
    assert old["complete"] is True
    for key, expected in (
        ("permanent_update_charge", 1),
        ("source_rows", 29),
        ("candidate_rows", 59),
        ("source_publications", 1),
        ("candidate_publications", 2),
    ):
        exact_count(old[key], expected)
    assert old["a_prefix_exact"] is True and old["frozen_a_statistics_exact"] is True
    assert len(old["events"]) == 3
    for event, expected_event in zip(
        old["events"], ((0, 29, 0, 0), (1, 29, 0, 0), (2, 59, 1, 1)), strict=True
    ):
        for name, count in zip(
            ("tick", "candidate_rows", "budget_updates", "applied"), expected_event, strict=True
        ):
            exact_count(event[name], count)
    for name, count in (("observed_at", 0), ("arrived_at", 2), ("applied_at", 2)):
        exact_count(old["applied"][name], count)
    assert old["applied"]["sample_id"] == "visual-B-pairs"
    assert old["applied"]["episode_id"] == "pick-cube-task-teacher-19"
    assert old["applied"]["diagnostic"]["definition"] == "continuous_nearest_bc_added_pairs_v1"
    exact_count(old["applied"]["diagnostic"]["value"], 30)
    raw = old["policy"]
    spec = ContinuousActionSpec(
        raw["spec"]["observation_dim"],
        tuple(raw["spec"]["action_units"]),
        tuple(raw["spec"]["lower_bounds"]),
        tuple(raw["spec"]["upper_bounds"]),
    )
    transform = raw["observation_standardization"]
    statistics = ObservationStandardization(
        tuple(transform["means"]), tuple(transform["scales"]), transform["fitted_rows"]
    )
    policy = NearestContinuousBCPolicy(
        spec, statistics, raw["max_prototypes"], raw["training_role"]
    )
    assert spec.observation_dim == 789 and statistics.fitted_rows == 29
    assert policy.max_prototypes == 256 and policy.training_role == "train"
    with np.load(npz_path, allow_pickle=False) as saved:
        assert set(saved.files) == {
            "warm_features",
            "warm_actions",
            "candidate_features",
            "candidate_actions",
        }
        warm_state = NearestContinuousBCSnapshot(
            policy, saved["warm_features"], saved["warm_actions"], 1, 29
        )
        candidate_state = NearestContinuousBCSnapshot(
            policy, saved["candidate_features"], saved["candidate_actions"], 2, 59
        )
    warm_state = validate_snapshot(warm_state, policy)
    candidate_state = validate_snapshot(candidate_state, policy)
    assert np.array_equal(warm_state.prototype_features, candidate_state.prototype_features[:29])
    assert np.array_equal(warm_state.prototype_actions, candidate_state.prototype_actions[:29])
    warm = _read_teacher(WARM_PATH, 17, visual_observation=True)
    new = _read_teacher(PRIOR_STAGE / "teacher-b.json", 19, visual_observation=True)
    assert (
        warm.spec == new.spec == spec and len(warm.transitions) == 29 and len(new.transitions) == 30
    )
    # Why: typed restoration alone cannot bind saved prototypes to the declared
    # TRAIN sources. Validate those59 rows without fitting or updating a learner.
    for episode, state, start in ((warm, warm_state, 0), (new, candidate_state, 29)):
        features = np.asarray([row.observation for row in episode.transitions], dtype=np.float64)
        targets = np.asarray([row.action for row in episode.transitions], dtype=np.float64)
        expected_features = standardize_observations(features, statistics, spec)
        assert np.array_equal(state.prototype_features[start:], expected_features)
        assert np.array_equal(state.prototype_actions[start:], targets)
    models = []
    for state in (warm_state, candidate_state):
        model = NumpyNearestContinuousBCLearner(policy)
        model.restore_state(state)
        models.append(model)
    audit.update(
        input_npz_bytes=npz_path.stat().st_size,
        original_permanent_update_charge=1,
        restored_model_rows=[29, 59],
        restored_model_publications=[1, 2],
        restored_prototype_numeric_bytes=[183976, 374296],
        fit_statistics_numeric_bytes=12624,
        historical_b_before=old["rollouts"]["b-before.json"]["sparse_return"],
        original_training_exposures=59,
        original_training_tick=2,
        source_restore_calls=2,
        source_validation_normalization_rows=59,
        source_validation_normalization_values=59 * 789,
    )
    return models[0], models[1], warm, new


def collect_guard(seed, audit):
    name = f"teacher{seed}.json"
    audit["teacher_attempts"] += 1
    sys.argv = [
        "teacher",
        "--guard-seed",
        str(seed),
        "--labels-arrived-at",
        "2",
        "--visual-observation",
        "--output",
        str(stage / name),
    ]
    code = teacher_cli.main()
    audit["teacher_returns"] += 1
    raw = prior.read_trace(stage / name)
    audit["teacher_results"].append(
        dict(
            seed=seed,
            qualified=raw["qualified"],
            error=raw.get("error"),
            work=raw.get("work"),
            visual_work=raw.get("visual_work"),
        )
    )
    assert code == 0 and raw["qualified"] is True, f"guard{seed} teacher did not qualify"
    assert raw["task"] == TASK_ID and raw["controller"] == CONTROL_MODE
    assert raw["role"] == "inner_guard" and type(raw["seed"]) is int and raw["seed"] == seed
    assert type(raw["guard_seed"]) is int and raw["guard_seed"] == seed
    assert type(raw["labels_arrived_at"]) is int and raw["labels_arrived_at"] == 2
    value = raw["candidate_episode"]
    # Reuse existing full core/recipe validation and arrival getter, not a new loader.
    core_spec = value["spec"]
    spec = ContinuousActionSpec(
        core_spec["observation_dim"],
        tuple(core_spec["action_units"]),
        tuple(core_spec["lower_bounds"]),
        tuple(core_spec["upper_bounds"]),
    )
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
    prior._check_visual_recipe(raw["observation_recipe"])
    result = TaskTeacherResult(
        episode,
        raw["observed_success"],
        raw["final_success"],
        raw["creation_attempts"],
        raw["geometry_attempts"],
        raw["geometry_returns"],
        raw["teacher_actions"],
        tuple(raw["stages"]),
        None,
        raw["error"],
        raw["traceback"],
        pick_cube_rgb_recipe(),
        None,
        seed,
        2,
    )
    try:
        result.guard_episode(now=1)
    except ValueError:
        pass
    else:
        raise AssertionError("guard labels released early")
    owned = result.guard_episode(now=2)
    rows = len(owned.transitions)
    prior.visual_work(raw, rows)
    assert all(
        type(value) is int and value >= 0
        for group in (raw["work"], raw["visual_work"])
        for value in group.values()
    )
    assert raw["context"] == owned.context
    for field in ("teacher_actions", "geometry_attempts", "geometry_returns"):
        exact_count(raw[field], rows)
    exact_count(raw["creation_attempts"], 1)
    audit["guards"].append(
        dict(
            seed=seed,
            rows=rows,
            arrived_at=2,
            released_at=2,
            prearrival_refused=True,
            qualified=True,
            role="inner_guard",
        )
    )
    return owned


def guard_batch(episode):
    episode = copy_continuous_episode(episode)
    assert episode.role == "inner_guard"
    return GuardBatch(
        episode.context,
        tuple((episode.episode_id, str(row.step)) for row in episode.transitions),
        2,
        np.asarray([row.observation for row in episode.transitions], dtype=np.float64),
        np.asarray([row.action for row in episode.transitions], dtype=np.float64),
        "inner_guard",
    )


def numeric_payload(state):
    return (
        state.prototype_features.nbytes
        + state.prototype_actions.nbytes
        + 16 * state.policy.spec.observation_dim
    )


def prediction_valid(value):
    return bool(
        type(value) is np.ndarray
        and value.dtype == np.dtype("float64")
        and value.ndim == 2
        and value.shape[1] == 4
        and len(value) > 0
        and np.isfinite(value).all()
        and np.all(np.abs(value) <= 1)
    )


def controller_for(actor, audit):
    def build(state):
        audit["builder_calls"] += 1
        owner = NumpyNearestContinuousBCLearner(state.policy)
        owner.restore_state(state)
        return owner

    def state_valid(state):
        try:
            validate_snapshot(state, state.policy)
            return True
        except ValueError:
            return False

    def digest(state):
        payload = pickle.dumps(state)
        audit["digest_calls"] += 1
        audit["digest_serialized_bytes"] += len(payload)
        return sha256(payload).hexdigest()

    evaluator = PromotionGuardEvaluator(
        build_learner=build,
        utility=lambda prediction, target: -float(np.mean((prediction - target) ** 2)),
        actions=lambda prediction: tuple("bounded" for _ in prediction),
        state_valid=state_valid,
        prediction_valid=prediction_valid,
        resource_bytes=numeric_payload,
        state_digest=digest,
        clock=time.monotonic,
    )
    return ServingPromotionController(
        actor,
        policy=POLICY,
        evaluator=evaluator,
        build_learner=build,
        state_digest=digest,
        max_pending=1,
    )


def run_case(output, audit):
    source, candidate_source, warm, new = load_models(audit)
    initial, candidate = source.snapshot_state(), candidate_source.snapshot_state()
    actor = PromotableActor(
        source,
        version="serving-0",
        configuration=ServingConfiguration(3, 2),
        feature_digest=lambda values: sha256(pickle.dumps(values)).hexdigest(),
        metadata={"allocation": "fixed_guard31_37", "training": "17_19"},
    )
    binding = bind_promotable_robot(actor)
    exact_count(binding.snapshot.generation, 0)
    clock = LogicalClock(2)
    budget = ToyBudgetSession(ToyExecutionBudget(max_training_updates=0), time.monotonic)
    runtime = ActorShadowRuntime(
        candidate_source,
        actor=actor,
        actor_version="serving-0",
        candidate_version="candidate-0",
        clock=clock,
        budget=budget,
        max_experiences=1,
        max_consolidations=0,
    )
    training_ids = frozenset(
        (ep.episode_id, str(row.step)) for ep in (warm, new) for row in ep.transitions
    )
    training_ids |= frozenset({(new.episode_id, "visual-B-pairs")})

    def owners(phase, expected):
        binding.check()
        prior.same_state(initial, source.snapshot_state())
        prior.same_state(candidate, candidate_source.snapshot_state())
        prior.same_state(candidate, runtime.candidate_snapshot().state)
        prior.same_state(expected, actor.serving_snapshot().model_state)
        assert budget.updates_completed == 0 and clock.now() == 2
        audit["owner_checks"].append(phase)

    owners("before_guards", initial)
    old = guard_batch(collect_guard(31, audit))
    owners("after_guard31", initial)
    new_guard = guard_batch(collect_guard(37, audit))
    owners("after_guard37", initial)
    assert not (
        set(old.sample_keys) & set(new_guard.sample_keys)
        or training_ids & (set(old.sample_keys) | set(new_guard.sample_keys))
    )
    audit["training_ids"] = sorted(training_ids)
    audit["guard_prediction_batch_upper_bound"] = 4
    audit["guard_prediction_rows_upper_bound"] = 2 * (
        len(old.sample_keys) + len(new_guard.sample_keys)
    )
    controller = controller_for(actor, audit)
    audit["prepare_attempts"] += 1
    try:
        ticket = controller.prepare(runtime, new_guard, old, now=2, training_ids=training_ids)
        report = ticket.report
    except PromotionRejected as rejection:
        ticket, report = None, rejection.report
    audit["prepare_returns"] += 1
    write_json(stage / "guard-report.json", asdict(report), 64 * 1024)
    complete_measurements = report.evidence.numerically_valid and all(
        value is not None for value in report.evidence.utilities
    )
    if complete_measurements:
        audit["guard_prediction_batches_returned"] = 4
        audit["guard_prediction_rows_derived"] = audit["guard_prediction_rows_upper_bound"]
        audit["guard_distance_candidates_derived"] = (
            len(old.sample_keys) + len(new_guard.sample_keys)
        ) * (29 + 59)
        audit["guard_distance_feature_values_derived"] = (
            audit["guard_distance_candidates_derived"] * 789
        )
        audit["guard_prediction_bytes_derived"] = 32 * audit["guard_prediction_rows_derived"]
    audit["decision"] = asdict(report.decision)
    owners("after_guard_evaluation", initial)
    if report.evidence.candidate_resource_bytes is not None:
        assert report.evidence.candidate_resource_bytes == numeric_payload(candidate)
    if ticket is not None:
        audit["commit_attempts"] += 1
        receipt = controller.commit(runtime, ticket)
        audit["commit_returns"] += 1
        exact_count(receipt.generation, 1)
        assert receipt.actor_version == "candidate-0"
        binding = bind_promotable_robot(actor)
        exact_count(binding.snapshot.generation, 1)
        assert binding.version == "candidate-0"
        owners("after_commit", candidate)
        for teacher, seed, name in ((new, 19, "b-serving.json"), (warm, 17, "a-serving.json")):
            owners(f"before_{seed}", candidate)
            sys.argv = ["frozen", "--visual-observation", "--output", str(stage / name)]
            audit["runtime_attempts"] += 1
            code = smoke.main(actor=actor, train_seed=seed)
            audit["runtime_returns"] += 1
            raw = prior.read_trace(stage / name)
            audit["runtime_results"].append(
                dict(
                    seed=seed,
                    complete=raw["complete"],
                    error=raw.get("error"),
                    work=raw.get("work"),
                    visual_work=raw.get("visual_work"),
                )
            )
            assert code == 0, "actual serving rollout did not complete"
            episode = prior.episode_from_trace(raw, teacher, seed)
            rows = len(episode.transitions)
            prior.visual_work(raw, rows)
            assert raw["policy"] == "frozen_promotable_nearest_continuous_bc"
            assert raw["actor_version"] == "candidate-0" and raw["actor_generation"] == 1
            assert all(
                raw[key] is True
                for key in (
                    "frozen_state_exact",
                    "original_owner_exact",
                    "actor_backend_exact",
                    "actor_version_exact",
                    "actor_generation_exact",
                    "actor_configuration_exact",
                    "actor_cache_exact",
                    "actor_metadata_exact",
                    "actor_last_cache_tick_exact",
                    "actor_serving_bundle_exact",
                    "actor_prediction_version_exact",
                )
            )
            assert raw["actor_prediction_versions"] == ["candidate-0"] * rows
            assert raw["actor_prediction_attempts"] == raw["actor_prediction_returns"] == rows
            assert raw["actor_distance_candidates_completed"] == rows * 59
            assert raw["actor_distance_feature_values_completed"] == rows * 59 * 789
            assert raw["nearest_selected_indices"] == [] and raw["nearest_prediction_returns"] == 0
            audit["rollouts"].append(
                dict(
                    seed=seed,
                    rows=rows,
                    sparse_return=raw["sparse_return"],
                    any_success=raw["any_success"],
                    final_success=raw["final_success"],
                    terminated=episode.transitions[-1].terminated,
                    truncated=episode.transitions[-1].truncated,
                    actual_actor=True,
                    generation=1,
                    version="candidate-0",
                    teacher_transition_exact=episode.transitions == teacher.transitions,
                    work=raw["work"],
                    visual_work=raw["visual_work"],
                )
            )
            owners(f"after_{seed}", candidate)
    else:
        assert report.decision.accepted is False
        owners("rejected_no_publication", initial)
    audit.update(
        outcome="accepted_published" if ticket is not None else "rejected_unchanged",
        final_actor_version=actor.version,
        final_actor_generation=actor.serving_snapshot().generation,
        current_training_updates=budget.updates_completed,
        retained_candidate_rows=59,
        candidate_numeric_payload=numeric_payload(candidate),
        known_actor_candidate_forks=2,
        case_restore_calls=2 + audit["builder_calls"],
        derived_app_restore_calls=(2 + int(ticket is not None)) if complete_measurements else None,
        snapshot_copy_validation_overhead_unmeasured=True,
    )
    measured = audit["teacher_results"] + audit["runtime_results"]
    audit["control_attempts"] = sum(row["work"]["step_attempts"] for row in measured)
    audit["known_control_physics_steps"] = sum(
        row["work"]["completed_control_physics_steps"] for row in measured
    )
    audit["visual_projection_returns"] = sum(
        row["visual_work"]["observation_returns"] for row in measured
    )
    assert len(measured) <= 4 and audit["control_attempts"] <= 200
    assert (
        audit["known_control_physics_steps"] <= 1000 and audit["visual_projection_returns"] <= 204
    )
    audit["raw_frame_bytes"] = audit["visual_projection_returns"] * 49152
    audit["visual_feature_values"] = audit["visual_projection_returns"] * 789
    audit["visual_feature_numeric_bytes"] = audit["visual_projection_returns"] * 6312
    summary = {
        key: audit[key]
        for key in (
            "outcome",
            "decision",
            "final_actor_version",
            "final_actor_generation",
            "current_training_updates",
            "original_permanent_update_charge",
            "guards",
            "rollouts",
        )
    }
    write_json(output, summary, 64 * 1024)
    audit["complete"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert (
        args.output.parent.resolve() == stage.resolve()
        and args.output.name == "policy-rollout.json"
    )
    for name in OUTPUTS:
        if (stage / name).exists():
            raise FileExistsError(f"existing native evidence: {name}")
    audit = dict(
        complete=False,
        teacher_attempts=0,
        teacher_returns=0,
        prepare_attempts=0,
        prepare_returns=0,
        commit_attempts=0,
        commit_returns=0,
        runtime_attempts=0,
        runtime_returns=0,
        builder_calls=0,
        digest_calls=0,
        digest_serialized_bytes=0,
        fit_calls=0,
        append_calls=0,
        optimizer_updates=0,
        training_replay_rows=0,
        probe_file_reads=0,
        final_file_reads=0,
        owner_checks=[],
        guards=[],
        teacher_results=[],
        rollouts=[],
        runtime_results=[],
        policy=asdict(POLICY),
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
    print(json.dumps(audit), flush=True)
    return 0 if audit["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
