"""Fixed lighting acquisition/return using existing nearest memory and stream APIs."""

import argparse
from dataclasses import asdict
import importlib
from io import BytesIO
import json
import math
from pathlib import Path
import time
import traceback
from typing import Any
from zipfile import ZipFile

import numpy as np

from scripts import maniskill_continuous_smoke as smoke
from scripts.run_native_stream_demo import _read_teacher, _unique_visual_fields
from src.adapters.numpy_nearest_continuous_bc import (
    OBJECTIVE,
    NearestContinuousBCPolicy,
    NearestContinuousBCSnapshot,
    NumpyNearestContinuousBCLearner,
    _snapshot,
)
from src.app.actor_shadow import ActorShadowRuntime
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.continuous_demonstration import continuous_training_pairs
from src.core.experience import (
    AppliedExperience,
    Experience,
    ExperiencePermissions,
    LabelArrival,
    LogicalClock,
)
from src.core.observation_standardization import (
    ObservationStandardization,
    standardize_observations,
)
from src.core.pick_cube_lighting_context import PickCubeLightingContext, pick_cube_lighting_context
from src.infra.maniskill_continuous import (
    ManiSkillLightingReadback,
    ManiSkillLightingWork,
    ManiSkillVisualWork,
    ManiSkillWork,
    validate_lighting_readback,
    validate_lighting_work,
    validate_lighting_visual_work,
)
from src.infra.maniskill_task_teacher import collect_task_teacher

prior = importlib.import_module("artifacts.runs.camera-context-return-20261019.native_case")
same_state, guard_owners = prior.same_state, prior.guard_owners
stage = Path(__file__).resolve().parent
SOURCE = stage.parent / "pick-cube-rgb-features-20261019"
WARM_PATH = stage.parent / "pick-cube-rgb-features-20261019" / "teacher-visual.json"


def exact_json(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(
        b, sort_keys=True, allow_nan=False
    )


def read_trace(path, cap=4 * 1024**2):
    with path.open("rb") as handle:
        payload = handle.read(cap + 1)
    assert len(payload) <= cap, "receipt exceeds its byte allowance"
    value = json.loads(payload, object_pairs_hook=_unique_visual_fields)
    json.dumps(value, allow_nan=False)
    return value


def retained(name, value):
    assert exact_json(read_trace(stage / name), value), "preceding retained evidence changed"


def read_arrays(path, audit):
    audit["source_archive_read_attempts"] = 1
    with path.open("rb") as handle:
        payload = handle.read(256 * 1024 + 1)
    audit.update(source_archive_file_bytes=len(payload))
    assert len(payload) == 184492 and len(payload) <= 256 * 1024
    shapes = dict(features=(29, 789), actions=(29, 4))
    # Reuse the accepted bounded header-before-allocation pattern, bound to the
    # two saved nearest arrays rather than inventing a checkpoint codec.
    with ZipFile(BytesIO(payload)) as archive:
        members = archive.infolist()
        assert len(members) == 2 and {item.filename for item in members} == {
            key + ".npy" for key in shapes
        }
        assert sum(item.file_size for item in members) <= 192 * 1024
        for item in members:
            with archive.open(item) as handle:
                assert np.lib.format.read_magic(handle) == (1, 0)
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(handle)
                assert (
                    shape == shapes[item.filename[:-4]]
                    and fortran is False
                    and dtype == np.dtype("float64")
                )
                assert handle.tell() + math.prod(shape) * 8 == item.file_size
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in shapes}
    assert all(value.dtype == np.float64 and np.isfinite(value).all() for value in arrays.values())
    audit.update(
        source_archive_read_returns=1,
        source_archive_numeric_bytes=183976,
        source_archive_values=22997,
    )
    return arrays


def load_sources(audit):
    warm = _read_teacher(WARM_PATH, 17, visual_observation=True)
    record = read_trace(SOURCE / "rollout-audit.json", 64 * 1024)
    reference = read_trace(SOURCE / "policy-rollout.json")
    assert record["complete"] is reference["complete"] is True
    assert record["original_full_state_exact"] is record["initial_visual_observation_exact"] is True
    for key, expected in dict(
        fit_returns=1,
        append_returns=1,
        fit_rows=29,
        append_rows=29,
        state_save_returns=1,
        prototype_numeric_bytes=183976,
    ).items():
        assert exact_json(record[key], expected), key
    raw = record["policy"]
    stats = raw["observation_standardization"]
    transform = ObservationStandardization(
        tuple(stats["means"]), tuple(stats["scales"]), stats["fitted_rows"]
    )
    policy = NearestContinuousBCPolicy(warm.spec, transform)
    assert len(warm.transitions) == transform.fitted_rows == 29
    assert warm.spec.observation_dim == len(transform.means) == len(transform.scales) == 789
    assert exact_json(raw, asdict(policy)) and exact_json(reference["learner_policy"], raw)
    assert reference["source_updates"] == 1 and type(reference["source_updates"]) is int
    assert (
        reference["source_training_rows"] == 29 and type(reference["source_training_rows"]) is int
    )
    assert reference["frozen_state_exact"] is reference["original_owner_exact"] is True
    assert (
        not {
            "lighting_context",
            "lighting_readback",
            "lighting_work",
            "camera_context",
            "mass_context",
            "mass_readback",
            "mass_work",
        }
        & reference.keys()
    )
    assert warm.context == reference["context"] == reference["episode"]["context"] == "pick-cube"
    episode_from_trace(reference, warm, 17)
    assert (
        reference["sparse_return"] == 1.0
        and reference["any_success"] is reference["final_success"] is True
    )
    arrays = read_arrays(SOURCE / "nearest-prototypes.npz", audit)
    # The accepted visual audit predates the file-byte field; its archive is
    # explicitly size/header/array bound above rather than retrospectively edited.
    features, actions = continuous_training_pairs(warm, role="train")
    normalized = standardize_observations(
        np.asarray(features, dtype=np.float64), transform, warm.spec
    )
    assert np.array_equal(normalized, arrays["features"]) and np.array_equal(
        np.asarray(actions, dtype=np.float64), arrays["actions"]
    )
    state = _snapshot(
        NearestContinuousBCSnapshot(policy, arrays["features"], arrays["actions"], 1, 29), policy
    )
    audit.update(
        source_policy=asdict(policy),
        source_updates=1,
        source_rows=29,
        source_binding_normalization_rows=29,
        source_binding_normalization_calls=1,
        source_binding_normalization_values=22881,
        source_statistic_values=1578,
        source_statistic_numeric_bytes=12624,
        historical_fit_calls=1,
        historical_fit_rows=29,
        historical_appended_rows=29,
        reference_schema="accepted_full_rgb789_trace_with_context_and_recipe",
    )
    return warm, state, reference


def collect_lighting_teacher(audit):
    audit["teacher_attempts"] = 1
    result = collect_task_teacher(
        visual_observation=True, lighting_context=pick_cube_lighting_context()
    )
    audit["teacher_returns"] = 1
    raw = dict(
        asdict(result),
        seed=17,
        role="train",
        task="PickCube-v1",
        controller="pd_ee_delta_pos",
        context=pick_cube_lighting_context().context,
    )
    try:
        raw["qualified"] = result.qualified
    except Exception as error:
        raw.update(qualified=False, qualification_error=f"{type(error).__name__}: {error}")
    audit["teacher"] = {
        key: raw[key]
        for key in (
            "qualified",
            "creation_attempts",
            "geometry_attempts",
            "geometry_returns",
            "teacher_actions",
            "observed_success",
            "final_success",
            "error",
            "work",
            "visual_work",
            "lighting_context",
            "lighting_readback",
            "lighting_work",
        )
    }
    # Preserve returned/paid work before qualification can stop the protocol.
    payload = json.dumps(raw, allow_nan=False).encode("utf8")
    assert len(payload) <= 4 * 1024**2
    with (stage / "teacher-b.json").open("xb") as handle:
        handle.write(payload)
    assert raw["qualified"] is True, "lighting teacher did not qualify; no dependent work admitted"
    new = result.training_episode()
    visual_work(raw, len(new.transitions))
    assert exact_json(asdict(new), raw["candidate_episode"])
    retained("teacher-b.json", raw)
    return new, raw


def visual_work(raw, rows):
    # The reused helper has no stage-bound IO. Validate scalar types first so
    # equality cannot admit bool counters, then use its original byte arithmetic.
    for name in ("work", "visual_work"):
        assert type(raw[name]) is dict
        assert all(type(value) is int and value >= 0 for value in raw[name].values())
    ManiSkillWork(**raw["work"])
    value = validate_lighting_visual_work(ManiSkillVisualWork(**raw["visual_work"]), steps=rows)
    prior.visual_work(raw, rows)
    return asdict(value)


def episode_from_trace(raw, teacher, seed):
    assert raw["task"] == "PickCube-v1" and raw["controller"] == "pd_ee_delta_pos"
    assert type(raw["sparse_return"]) in (int, float) and math.isfinite(raw["sparse_return"])
    episode = prior.episode_from_trace(raw, teacher, seed)
    assert episode.spec.observation_dim == 789
    assert all(
        0.0 <= pixel <= 1.0
        for row in episode.transitions
        for observation in (row.observation, row.next_observation)
        for pixel in observation[21:]
    )
    visual_work(raw, len(episode.transitions))
    return episode


def rollout(
    owner,
    teacher,
    name,
    audit,
    *,
    actor=False,
    lighting_context=None,
    preceding=(),
    receipt_runtime=None,
    expected_lighting_readback=None,
    expected_state=None,
):
    captured = owner.snapshot_state()
    before = captured.state if actor else captured
    assert expected_state is not None
    same_state(expected_state, before)
    if actor:
        assert captured.actor_version == owner.version == "serving-0"
    if receipt_runtime is not None and "applied" in audit:
        observed_receipts = [asdict(value) for value in receipt_runtime.applied_updates]
        assert exact_json(observed_receipts, [audit["applied"]]), "preceding append receipt changed"
    # Snapshot/receipt getters may run callbacks; reread preceding evidence AFTER
    # those observations and immediately before admitting another native call.
    for previous_name, previous_raw in preceding:
        retained(previous_name, previous_raw)
    row = dict(name=name, attempted=True, returned=False, qualified=False)
    audit["rollouts"].append(row)
    options = dict(actor=owner) if actor else dict(learner=owner)
    if lighting_context is not None:
        options["lighting_context"] = lighting_context
    outcome = smoke.run_frozen_rollout(
        stage / name, train_seed=17, visual_observation=True, **options
    )
    row.update(returned=True, observed=smoke._rollout_summary(outcome, 17))
    same_state(before, owner.snapshot_state().state if actor else owner.snapshot_state())
    raw = read_trace(stage / name)
    assert exact_json(raw, outcome.report), "returned/retained rollout differs"
    episode = episode_from_trace(raw, teacher, 17)
    assert raw["frozen_state_exact"] is raw["original_owner_exact"] is True
    assert exact_json(raw["learner_policy"], asdict(before.policy))
    assert exact_json(raw["source_updates"], before.completed_updates) and exact_json(
        raw["source_training_rows"], before.training_examples
    )
    rows, prototypes = len(episode.transitions), before.training_examples
    counter_names = [
        "prediction_attempts",
        "prediction_returns",
        "validated_prediction_rows",
        "validated_prediction_bytes",
        "optimizer_updates",
    ]
    for counter_prefix in ("actor", "nearest"):
        counter_names.extend(
            counter_prefix + suffix
            for suffix in (
                "_prediction_attempts",
                "_prediction_returns",
                "_distance_candidate_upper_bound",
                "_distance_candidates_completed",
                "_distance_feature_upper_bound",
                "_distance_feature_values_completed",
            )
        )
    assert all(type(raw[key]) is int and 0 <= raw[key] < 2**63 for key in counter_names)
    assert (
        raw["prediction_attempts"]
        == raw["prediction_returns"]
        == raw["validated_prediction_rows"]
        == rows
    )
    assert exact_json(raw["validated_prediction_bytes"], 32 * rows) and exact_json(
        raw["optimizer_updates"], 0
    )
    prefix = "actor" if actor else "nearest"
    assert raw[prefix + "_prediction_attempts"] == raw[prefix + "_prediction_returns"] == rows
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
    if actor:
        assert (
            raw["actor_version_exact"]
            is raw["actor_backend_exact"]
            is raw["actor_prediction_version_exact"]
            is True
        )
        assert raw["actor_prediction_versions"] == ["serving-0"] * rows
    else:
        assert len(raw["nearest_selected_indices"]) == rows
        for x, index in zip(episode.transitions, raw["nearest_selected_indices"], strict=True):
            assert type(index) is int and 0 <= index < prototypes
            assert list(x.action) == before.prototype_actions[index].astype(np.float32).tolist()
    if lighting_context is not None:
        assert raw["lighting_context_exact"] is True and exact_json(
            raw["lighting_context"], asdict(lighting_context)
        )
        value = raw["lighting_readback"]
        observed = validate_lighting_readback(
            ManiSkillLightingReadback(
                PickCubeLightingContext(**value["context"]),
                tuple(value["source_ambient_rgb"]),
                tuple(value["applied_ambient_rgb"]),
            ),
            lighting_context,
        )
        assert expected_lighting_readback is not None
        assert exact_json(raw["lighting_readback"], expected_lighting_readback), (
            "lighting readback differs from qualified teacher"
        )
        work = validate_lighting_work(ManiSkillLightingWork(**raw["lighting_work"]))
        assert (
            work.read_attempts == work.read_returns == 4 + 2 * rows
            and work.write_attempts == work.write_returns == 1
            and work.refresh_attempts == work.refresh_returns == 1
            and work.discarded_reset_observations == 1
        )
        row.update(lighting_readback=asdict(observed), lighting_work=asdict(work))
    else:
        assert not {
            "lighting_context",
            "lighting_readback",
            "lighting_work",
            "camera_context",
            "mass_context",
            "mass_readback",
            "mass_work",
        } & set(raw)
    row.update(
        qualified=True,
        rows=rows,
        sparse_return=raw["sparse_return"],
        any_success=raw["any_success"],
        final_success=raw["final_success"],
        work=raw["work"],
        distance_candidates=rows * prototypes,
        distance_feature_values=rows * prototypes * 789,
        prediction_bytes=32 * rows,
        teacher_reconstruction_exact=episode.transitions == teacher.transitions,
        visual_work=visual_work(raw, rows),
    )
    return raw


def run_case(output, audit):
    warm, initial, reference = load_sources(audit)
    new, teacher_raw = collect_lighting_teacher(audit)
    assert (
        new.spec == warm.spec
        and new.role == "train"
        and new.context == pick_cube_lighting_context().context
    )
    n, old_rows = len(new.transitions), initial.training_examples
    assert 1 <= n <= 50 and old_rows == len(warm.transitions)
    before, after = warm.transitions[0].observation, new.transitions[0].observation
    rgb_changes = [abs(left - right) for left, right in zip(before[21:], after[21:], strict=True)]
    audit["initial_lighting_effect"] = dict(
        physical_prefix_exact=before[:21] == after[:21],
        differing_rgb_coordinates=sum(value != 0.0 for value in rgb_changes),
        rgb_mean_absolute_change=sum(rgb_changes) / 768,
        rgb_max_absolute_change=max(rgb_changes),
        scope="descriptive only; no pixel-effect or learning-gain admission gate",
    )
    retained("teacher-b.json", teacher_raw)
    audit["constructor_attempts"] = 1
    source = NumpyNearestContinuousBCLearner(initial.policy)
    audit["constructor_returns"] = 1
    audit["restore_attempts"] = 1
    source.restore_state(initial)
    audit["restore_returns"] = 1
    same_state(initial, source.snapshot_state())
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
    try:
        guard_owners(source, runtime, initial, initial, audit, "before_baseline")
        retained("teacher-b.json", teacher_raw)
        pre = rollout(
            runtime.actor,
            new,
            "b-before.json",
            audit,
            actor=True,
            lighting_context=pick_cube_lighting_context(),
            preceding=(("teacher-b.json", teacher_raw),),
            receipt_runtime=runtime,
            expected_lighting_readback=teacher_raw["lighting_readback"],
            expected_state=initial,
        )
        guard_owners(source, runtime, initial, initial, audit, "after_baseline")
        retained("b-before.json", pre)
        features, targets = continuous_training_pairs(new, role="train")
        runtime.record_experience(
            Experience(
                "lighting-B-pairs",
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
            guard_owners(source, runtime, initial, initial, audit, f"withheld{tick}")
            retained("b-before.json", pre)
            audit["events"].append(
                dict(tick=tick, candidate_rows=old_rows, budget_updates=0, applied=0)
            )
        clock.advance_to(2)
        guard_owners(source, runtime, initial, initial, audit, "before_labels")
        retained("teacher-b.json", teacher_raw)
        retained("b-before.json", pre)
        runtime.record_label(
            LabelArrival(
                "lighting-B-label",
                "lighting-B-pairs",
                new.episode_id,
                2,
                "serving-0",
                np.asarray(targets, dtype=np.float64),
            )
        )
        guard_owners(source, runtime, initial, initial, audit, "after_label_before_append")
        assert clock.now() == 2 and budget.updates_completed == 0
        retained("teacher-b.json", teacher_raw)
        retained("b-before.json", pre)
        audit.update(runtime_append_attempts=1, runtime_append_row_upper_bound=n)
        applied: tuple[AppliedExperience, ...] = ()
        update_started = time.monotonic()
        try:
            applied = runtime.train_ready(max_updates=1)
        finally:
            audit.update(
                paid_updates_after_return=budget.updates_completed,
                paid_replay_rows_after_return=budget.replay_examples_completed,
                logical_clock_after_append_return=clock.now(),
                runtime_append_returns=len(applied),
                runtime_append_elapsed_seconds=time.monotonic() - update_started,
                returned_applied=[asdict(row) for row in applied],
            )
            try:
                audit["retained_applied"] = [asdict(row) for row in runtime.applied_updates]
            except Exception as error:
                audit["receipt_read_error"] = f"{type(error).__name__}: {error}"
            try:
                observed = runtime.candidate_snapshot().state
                audit["retained_candidate"] = dict(
                    completed_updates=observed.completed_updates,
                    training_examples=observed.training_examples,
                )
            except Exception as error:
                audit["candidate_read_error"] = f"{type(error).__name__}: {error}"
        assert len(applied) == budget.updates_completed == 1
        receipt = applied[0]
        audit["applied"] = asdict(receipt)
        expected_receipt = dict(
            sample_id="lighting-B-pairs",
            episode_id=new.episode_id,
            event_id="lighting-B-label",
            actor_version="serving-0",
            learner_version="candidate-0",
            observed_at=0,
            arrived_at=2,
            applied_at=2,
            update_number=1,
            diagnostic=dict(definition=OBJECTIVE, value=n),
        )
        assert exact_json(audit["applied"], expected_receipt), "returned append receipt changed"
        assert exact_json(audit["returned_applied"], audit["retained_applied"]), (
            "retained append receipt differs"
        )
        final = runtime.candidate_snapshot().state
        assert (
            final.completed_updates == initial.completed_updates + 1
            and final.training_examples == old_rows + n <= 79
        )
        assert (
            final.policy == initial.policy
            and np.array_equal(final.prototype_features[:old_rows], initial.prototype_features)
            and np.array_equal(final.prototype_actions[:old_rows], initial.prototype_actions)
        )
        guard_owners(source, runtime, initial, final, audit, "before_empty_poll")
        retained("b-before.json", pre)
        assert runtime.train_ready(max_updates=1) == () and budget.updates_completed == 1
        audit["events"].append(
            dict(tick=2, candidate_rows=old_rows + n, budget_updates=1, applied=1)
        )
        guard_owners(source, runtime, initial, final, audit, "after_append")
        retained("b-before.json", pre)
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
        audit["readout_constructor_attempts"] = 1
        model = NumpyNearestContinuousBCLearner(initial.policy)
        audit["readout_constructor_returns"] = 1
        audit["readout_restore_attempts"] = 1
        model.restore_state(final)
        audit["readout_restore_returns"] = 1
        post = rollout(
            model,
            new,
            "b-after.json",
            audit,
            lighting_context=pick_cube_lighting_context(),
            preceding=(("teacher-b.json", teacher_raw), ("b-before.json", pre)),
            receipt_runtime=runtime,
            expected_lighting_readback=teacher_raw["lighting_readback"],
            expected_state=final,
        )
        guard_owners(source, runtime, initial, final, audit, "after_candidate_B")
        retained("b-before.json", pre)
        retained("b-after.json", post)
        returned = rollout(
            model,
            warm,
            output.name,
            audit,
            preceding=(("b-before.json", pre), ("b-after.json", post)),
            receipt_runtime=runtime,
            expected_state=final,
        )
        guard_owners(source, runtime, initial, final, audit, "after_A_return")
        same_state(final, model.snapshot_state())
        for name, raw in (
            ("teacher-b.json", teacher_raw),
            ("b-before.json", pre),
            ("b-after.json", post),
            (output.name, returned),
        ):
            retained(name, raw)
        keys = ("sparse_return", "any_success", "final_success")
        audit["b_after_minus_before"] = {key: float(post[key]) - float(pre[key]) for key in keys}
        audit["a_reference_minus_return_retention_loss"] = {
            key: float(reference[key]) - float(returned[key]) for key in keys
        }
        rollouts = audit["rollouts"]
        controls = n + sum(row["rows"] for row in rollouts)
        queries = sum(row["rows"] for row in rollouts)
        encodings = n + 1 + sum(row["rows"] + 1 for row in rollouts)
        assert controls <= 200
        assert queries <= 150 and encodings <= 204
        assert sum(row["distance_candidates"] for row in rollouts) <= 10350
        assert sum(row["distance_feature_values"] for row in rollouts) <= 8166150
        audit.update(
            complete=True,
            source_full_state_exact=True,
            actor_unchanged=True,
            candidate_prefix_exact=True,
            source_updates=initial.completed_updates,
            source_rows=old_rows,
            candidate_updates=final.completed_updates,
            candidate_rows=final.training_examples,
            control_attempts=controls,
            known_control_physics_steps=5 * controls,
            visual_encodings=encodings,
            raw_frame_input_bytes=encodings * 49152,
            returned_feature_values=encodings * 789,
            returned_feature_numeric_bytes=encodings * 6312,
            lighting_native_reads=sum(
                row["lighting_work"]["read_attempts"] for row in rollouts if "lighting_work" in row
            )
            + teacher_raw["lighting_work"]["read_attempts"],
            lighting_native_writes=3,
            lighting_observation_refreshes=3,
            discarded_reset_observations=3,
            prediction_rows=queries,
            prediction_bytes=32 * queries,
            normalization_calls=1 + queries,
            normalization_rows=n + sum(row["rows"] for row in rollouts),
            normalization_values=789 * (n + sum(row["rows"] for row in rollouts)),
            distance_candidates=sum(row["distance_candidates"] for row in rollouts),
            distance_feature_values=sum(row["distance_feature_values"] for row in rollouts),
            source_prototype_numeric_bytes=old_rows * 793 * 8,
            candidate_prototype_numeric_bytes=(old_rows + n) * 793 * 8,
            prototype_growth_numeric_bytes=n * 793 * 8,
            inbox_numeric_bytes=n * 793 * 8,
        )
    finally:
        audit.update(
            permanent_update_charge=budget.updates_completed,
            permanent_replay_rows=budget.replay_examples_completed,
            logical_clock=clock.now(),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert args.output.resolve() == stage / "policy-rollout.json"
    for name in (
        "policy-rollout.json",
        "teacher-b.json",
        "b-before.json",
        "b-after.json",
        "prototype-states.npz",
        "rollout-audit.json",
    ):
        if (stage / name).exists():
            raise FileExistsError(f"existing native evidence:{name}")
    audit: dict[str, Any] = dict(
        complete=False,
        teacher_attempts=0,
        teacher_returns=0,
        constructor_attempts=0,
        restore_attempts=0,
        runtime_append_attempts=0,
        runtime_append_returns=0,
        fit_calls=0,
        warm_append_calls=0,
        optimizer_updates=0,
        replay_rows=0,
        guard_reads=0,
        probe_reads=0,
        final_reads=0,
        promotion_calls=0,
        permanent_update_charge=0,
        guards=[],
        events=[],
        rollouts=[],
        hidden_constructor_reset_physics_unmeasured=True,
    )
    started = time.monotonic()
    try:
        run_case(args.output, audit)
    except Exception as error:
        audit.update(
            complete=False,
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
    audit["elapsed_seconds"] = time.monotonic() - started
    payload = json.dumps(audit, allow_nan=False, separators=(",", ":")).encode("utf8")
    assert len(payload) <= 64 * 1024
    print(payload.decode("utf8"), flush=True)
    with (stage / "rollout-audit.json").open("xb") as handle:
        handle.write(payload)
    return 0 if audit["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
