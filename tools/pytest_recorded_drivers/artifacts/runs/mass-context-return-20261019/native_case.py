"""Fixed mass acquisition/return using existing nearest memory and stream APIs."""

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
from src.core.continuous_demonstration import (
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
from src.core.observation_standardization import (
    ObservationStandardization,
    standardize_observations,
)
from src.core.pick_cube_mass_context import PickCubeMassContext, pick_cube_mass_context
from src.infra.maniskill_continuous import (
    ManiSkillMassReadback,
    ManiSkillMassWork,
    validate_mass_readback,
    validate_mass_work,
)
from src.infra.maniskill_task_teacher import collect_task_teacher

prior = importlib.import_module("artifacts.runs.camera-context-return-20261019.native_case")
same_state, guard_owners = prior.same_state, prior.guard_owners
stage = Path(__file__).resolve().parent
SOURCE = stage.parent / "continuous-nearest-bc-20261019"
WARM_PATH = stage.parent / "pick-cube-task-teacher-20261019" / "teacher-smoke.json"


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
    with path.open("rb") as handle:
        payload = handle.read(64 * 1024 + 1)
    audit.update(source_archive_read_attempts=1, source_archive_file_bytes=len(payload))
    assert len(payload) <= 64 * 1024
    shapes = dict(features=(29, 42), actions=(29, 4))
    # Reuse the accepted bounded header-before-allocation pattern, bound to the
    # two saved nearest arrays rather than inventing a checkpoint codec.
    with ZipFile(BytesIO(payload)) as archive:
        members = archive.infolist()
        assert len(members) == 2 and {item.filename for item in members} == {
            key + ".npy" for key in shapes
        }
        assert sum(item.file_size for item in members) <= 16 * 1024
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
        source_archive_numeric_bytes=10672,
        source_archive_values=1334,
    )
    return arrays


def load_sources(audit):
    warm = _read_teacher(WARM_PATH, 17)
    record = read_trace(SOURCE / "rollout-audit.json", 64 * 1024)
    reference = read_trace(SOURCE / "policy-rollout.json")
    assert record["complete"] is reference["complete"] is True
    for key, expected in dict(
        fit_returns=1,
        append_returns=1,
        rows=29,
        state_save_returns=1,
        prototype_numeric_bytes=10672,
    ).items():
        assert exact_json(record[key], expected), key
    raw = record["policy"]
    stats = raw["observation_standardization"]
    transform = ObservationStandardization(
        tuple(stats["means"]), tuple(stats["scales"]), stats["fitted_rows"]
    )
    policy = NearestContinuousBCPolicy(warm.spec, transform)
    assert len(warm.transitions) == transform.fitted_rows == 29
    assert exact_json(raw, asdict(policy)) and exact_json(reference["learner_policy"], raw)
    assert reference["source_updates"] == 1 and type(reference["source_updates"]) is int
    assert (
        reference["source_training_rows"] == 29 and type(reference["source_training_rows"]) is int
    )
    assert reference["frozen_state_exact"] is reference["original_owner_exact"] is True
    # Why: this fixed accepted source predates top-level context/recipe fields.
    # Bind its recorded inner context explicitly; never backfill fresh traces.
    assert "context" not in reference and "observation_recipe" not in reference
    assert not {"mass_context", "mass_readback", "mass_work", "camera_context"} & reference.keys()
    assert warm.context == reference["episode"]["context"] == "pick-cube"
    source_view = dict(reference, context=reference["episode"]["context"], observation_recipe=None)
    episode_from_trace(source_view, warm, 17)
    assert (
        reference["sparse_return"] == 1.0
        and reference["any_success"] is reference["final_success"] is True
    )
    arrays = read_arrays(SOURCE / "nearest-prototypes.npz", audit)
    assert exact_json(record["state_file_bytes"], audit["source_archive_file_bytes"])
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
        source_binding_normalization_values=1218,
        historical_fit_calls=1,
        historical_fit_rows=29,
        historical_appended_rows=29,
        reference_schema="accepted_pre_context_state_trace",
    )
    return warm, state, reference


def collect_mass_teacher(audit):
    audit["teacher_attempts"] = 1
    result = collect_task_teacher(mass_context=pick_cube_mass_context())
    audit["teacher_returns"] = 1
    raw = dict(
        asdict(result),
        seed=17,
        role="train",
        task="PickCube-v1",
        controller="pd_ee_delta_pos",
        context=pick_cube_mass_context().context,
    )
    try:
        raw["qualified"] = result.qualified
    except Exception as error:
        raw.update(qualified=False, qualification_error=f"{type(error).__name__}: {error}")
    # Preserve returned/paid work before qualification can stop the protocol.
    with (stage / "teacher-b.json").open("x", encoding="utf8") as handle:
        json.dump(raw, handle, allow_nan=False)
    audit["teacher"] = {
        key: raw[key]
        for key in (
            "qualified",
            "observed_success",
            "final_success",
            "error",
            "work",
            "mass_context",
            "mass_readback",
            "mass_work",
        )
    }
    assert raw["qualified"] is True, "mass teacher did not qualify; no dependent work admitted"
    new = result.training_episode()
    assert exact_json(asdict(new), raw["candidate_episode"])
    retained("teacher-b.json", raw)
    return new, raw


def episode_from_trace(raw, teacher, seed):
    assert raw["complete"] is True and raw.get("error") is None
    assert raw["role"] == "train" and type(raw["seed"]) is int and raw["seed"] == seed
    assert raw["task"] == "PickCube-v1" and raw["controller"] == "pd_ee_delta_pos"
    assert raw["context"] == teacher.context and raw["observation_recipe"] is None
    value = raw["episode"]
    assert exact_json(value["spec"], asdict(teacher.spec))
    episode = ContinuousEpisode(
        value["episode_id"],
        value["context"],
        value["role"],
        teacher.spec,
        tuple(
            ContinuousTransition(
                x["step"],
                tuple(x["observation"]),
                tuple(x["action"]),
                x["reward"],
                tuple(x["next_observation"]),
                x["terminated"],
                x["truncated"],
            )
            for x in value["transitions"]
        ),
    )
    assert (
        episode.episode_id == f"pick-cube-smoke-{seed}"
        and episode.role == "train"
        and episode.context == teacher.context
    )
    assert (
        1 <= len(episode.transitions) <= 50
        and episode.transitions[0].observation == teacher.transitions[0].observation
    )
    assert all(x.reward in (0.0, 1.0) for x in episode.transitions)
    assert type(raw["sparse_return"]) in (int, float) and raw["sparse_return"] == sum(
        x.reward for x in episode.transitions
    )
    assert raw["any_success"] is any(x.reward == 1.0 for x in episode.transitions)
    assert raw["final_success"] is (episode.transitions[-1].reward == 1.0)
    rows = len(episode.transitions)
    for key, expected in dict(
        step_attempts=rows,
        completed_steps=rows,
        completed_control_physics_steps=5 * rows,
        possible_failed_physics_steps=0,
    ).items():
        assert exact_json(raw["work"][key], expected), key
    return episode


def rollout(
    owner,
    teacher,
    name,
    audit,
    *,
    actor=False,
    mass_context=None,
    preceding=(),
    receipt_runtime=None,
    expected_mass_readback=None,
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
    if mass_context is not None:
        options["mass_context"] = mass_context
    outcome = smoke.run_frozen_rollout(stage / name, train_seed=17, **options)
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
        == rows * prototypes * 42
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
    if mass_context is not None:
        assert raw["mass_context_exact"] is True and exact_json(
            raw["mass_context"], asdict(mass_context)
        )
        value = raw["mass_readback"]
        observed = validate_mass_readback(
            ManiSkillMassReadback(
                PickCubeMassContext(**value["context"]),
                value["source_mass_kg"],
                value["applied_mass_kg"],
            ),
            mass_context,
        )
        assert expected_mass_readback is not None
        assert exact_json(raw["mass_readback"], expected_mass_readback), (
            "mass readback differs from qualified teacher"
        )
        work = validate_mass_work(ManiSkillMassWork(**raw["mass_work"]))
        assert (
            work.read_attempts == work.read_returns == 4 + 2 * rows
            and work.write_attempts == work.write_returns == 1
        )
        row.update(mass_readback=asdict(observed), mass_work=asdict(work))
    else:
        assert not {"mass_context", "mass_readback", "mass_work"} & set(raw)
    row.update(
        qualified=True,
        rows=rows,
        sparse_return=raw["sparse_return"],
        any_success=raw["any_success"],
        final_success=raw["final_success"],
        work=raw["work"],
        distance_candidates=rows * prototypes,
        distance_feature_values=rows * prototypes * 42,
        prediction_bytes=32 * rows,
        teacher_reconstruction_exact=episode.transitions == teacher.transitions,
    )
    return raw


def run_case(output, audit):
    warm, initial, reference = load_sources(audit)
    new, teacher_raw = collect_mass_teacher(audit)
    assert (
        new.spec == warm.spec
        and new.role == "train"
        and new.context == pick_cube_mass_context().context
    )
    n, old_rows = len(new.transitions), initial.training_examples
    assert 1 <= n <= 50 and old_rows == len(warm.transitions)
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
            mass_context=pick_cube_mass_context(),
            preceding=(("teacher-b.json", teacher_raw),),
            receipt_runtime=runtime,
            expected_mass_readback=teacher_raw["mass_readback"],
            expected_state=initial,
        )
        guard_owners(source, runtime, initial, initial, audit, "after_baseline")
        retained("b-before.json", pre)
        features, targets = continuous_training_pairs(new, role="train")
        runtime.record_experience(
            Experience(
                "mass-B-pairs",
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
                "mass-B-label",
                "mass-B-pairs",
                new.episode_id,
                2,
                "serving-0",
                np.asarray(targets, dtype=np.float64),
            )
        )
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
            sample_id="mass-B-pairs",
            episode_id=new.episode_id,
            event_id="mass-B-label",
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
            mass_context=pick_cube_mass_context(),
            preceding=(("teacher-b.json", teacher_raw), ("b-before.json", pre)),
            receipt_runtime=runtime,
            expected_mass_readback=teacher_raw["mass_readback"],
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
        for name, raw in (("b-before.json", pre), ("b-after.json", post), (output.name, returned)):
            retained(name, raw)
        keys = ("sparse_return", "any_success", "final_success")
        audit["b_after_minus_before"] = {key: float(post[key]) - float(pre[key]) for key in keys}
        audit["a_reference_minus_return_retention_loss"] = {
            key: float(reference[key]) - float(returned[key]) for key in keys
        }
        rollouts = audit["rollouts"]
        controls = n + sum(row["rows"] for row in rollouts)
        assert controls <= 200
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
            normalization_rows=n + sum(row["rows"] for row in rollouts),
            normalization_values=42 * (n + sum(row["rows"] for row in rollouts)),
            distance_candidates=sum(row["distance_candidates"] for row in rollouts),
            distance_feature_values=sum(row["distance_feature_values"] for row in rollouts),
            source_prototype_numeric_bytes=old_rows * 46 * 8,
            candidate_prototype_numeric_bytes=(old_rows + n) * 46 * 8,
            prototype_growth_numeric_bytes=n * 46 * 8,
            inbox_numeric_bytes=n * 46 * 8,
        )
    finally:
        audit.update(permanent_update_charge=budget.updates_completed, logical_clock=clock.now())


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
