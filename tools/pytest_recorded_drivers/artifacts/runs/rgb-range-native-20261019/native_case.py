"""ONE unchanged range24 reproduction, then existing frozen TRAIN17/19 rollout."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time
import traceback
from typing import Any

from scripts import maniskill_continuous_smoke as smoke
from scripts.run_native_stream_demo import _read_teacher
from src.adapters.continuous_learnability_demo import run_continuous_learnability, _same_state
from src.core.observation_standardization import ObservationStandardization
from src.core.pick_cube_rgb_features import pick_cube_rgb_recipe
from src.core.pick_cube_rgb_standardization import DEFINITION
from src.core.continuous_bc import OBJECTIVE
from src.infra.maniskill_continuous import ACTION_UNITS

# Existing accepted parsing/recipe/source/work checks, not a new simulator loop.
import importlib

trace_helpers = importlib.import_module("artifacts.runs.visual-context-return-20261019.native_case")
stage = Path(__file__).resolve().parent


def write_json(path: Path, value, cap: int) -> None:
    payload = json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n"
    if len(payload.encode("utf8")) > cap:
        raise ValueError(f"{path.name} exceeds its frozen report bound")
    with path.open("x", encoding="utf8") as handle:
        handle.write(payload)


def near(observed, expected) -> None:
    if (
        type(observed) not in (int, float)
        or type(expected) not in (int, float)
        or not math.isfinite(observed)
        or not math.isfinite(expected)
        or not math.isclose(observed, expected, rel_tol=0.0, abs_tol=1e-10)
    ):
        raise ValueError("fixed recipe reproduction exceeds declared absolute tolerance")


def exact_json(observed, expected) -> bool:
    # JSON distinguishes bool/int/float and normalizes tuple/list containers.
    return json.dumps(observed, sort_keys=True, allow_nan=False) == json.dumps(
        expected, sort_keys=True, allow_nan=False
    )


def verify_reproduction(report, previous) -> None:
    if report["complete"] is not True or previous["complete"] is not True:
        raise ValueError("both fixed recipe reports must be complete")
    for name in ("policy", "settings", "source_episodes", "progress", "work"):
        if not exact_json(report[name], previous[name]):
            raise ValueError(f"fixed recipe {name} differs")
    if report["expected_standardization_checked"] is not True:
        raise ValueError("accepted A statistics were not checked before training")
    if (
        len(report["applied_updates"]) != 24
        or len(previous["applied_updates"]) != 24
        or len(report["events"]) != 24
    ):
        raise ValueError("fixed recipe requires exactly24 updates/events")
    for actual, expected in zip(
        report["applied_updates"], previous["applied_updates"], strict=True
    ):
        if actual.keys() != expected.keys():
            raise ValueError("reproduced receipt schema differs")
        for name in expected:
            if name != "diagnostic" and not exact_json(actual[name], expected[name]):
                raise ValueError("reproduced receipt identity/clock/charge differs")
        if actual["diagnostic"]["definition"] != expected["diagnostic"]["definition"]:
            raise ValueError("fixed objective differs")
        near(actual["diagnostic"]["value"], expected["diagnostic"]["value"])
    if len(report["checkpoints"]) != 4 or len(previous["checkpoints"]) != 4:
        raise ValueError("fixed recipe endpoints are incomplete")
    for actual, expected in zip(report["checkpoints"], previous["checkpoints"], strict=True):
        for key in ("updates", "training_examples", "state_exact", "owners_exact"):
            if (
                not exact_json(actual[key], expected[key])
                or actual["state_exact"] is not True
                or actual["owners_exact"] is not True
            ):
                raise ValueError("fixed endpoint identity/state differs")
        for name in ("warm", "new"):
            if not exact_json(
                actual["contexts"][name]["episode_id"], expected["contexts"][name]["episode_id"]
            ):
                raise ValueError("fixed endpoint episode identity differs")
            near(
                actual["contexts"][name]["residual"]["residuals"]["overall"]["normalized_half_mse"],
                expected["contexts"][name]["residual"]["residuals"]["overall"][
                    "normalized_half_mse"
                ],
            )
    if report["metrics"].keys() != previous["metrics"].keys():
        raise ValueError("fixed signed metrics differ")
    for name in report["metrics"]:
        near(report["metrics"][name], previous["metrics"][name])


def require_range_normalization(report) -> None:
    """Gate this fixed intervention before paid reproduction or native controls."""
    if type(report) is not dict:
        raise ValueError("fixed range report must be an exact dictionary")
    expected = dict(
        definition=DEFINITION,
        recipe=asdict(pick_cube_rgb_recipe()),
        fitted_prefix_dimensions=21,
        fixed_range_dimensions=768,
        rgb_mean=0.5,
        rgb_scale=0.5,
        range_validation_rows=88,
        terminal_range_validation_rows=3,
    )
    if report.get("complete") is not True or not exact_json(
        report.get("input_normalization"), expected
    ):
        raise ValueError("fixed range normalization metadata differs")
    policy = report.get("policy")
    keys = {
        "spec",
        "hidden_dim",
        "seed",
        "learning_rate",
        "momentum",
        "training_role",
        "observation_standardization",
        "binary_gripper_axis",
    }
    if type(policy) is not dict or policy.keys() != keys:
        raise ValueError("fixed range policy schema differs")
    for name, value in dict(
        hidden_dim=64,
        seed=17,
        learning_rate=0.01,
        momentum=0.9,
        training_role="train",
        binary_gripper_axis=None,
    ).items():
        if not exact_json(policy[name], value):
            raise ValueError(f"fixed range policy {name} differs")
    if not exact_json(
        policy["spec"],
        dict(
            observation_dim=789,
            action_units=ACTION_UNITS,
            lower_bounds=(-1.0,) * 4,
            upper_bounds=(1.0,) * 4,
        ),
    ):
        raise ValueError("fixed range robot spec differs")
    raw = policy["observation_standardization"]
    if type(raw) is not dict or raw.keys() != {"means", "scales", "fitted_rows"}:
        raise ValueError("fixed range statistics schema differs")
    if type(raw["means"]) not in (list, tuple) or type(raw["scales"]) not in (list, tuple):
        raise ValueError("fixed range statistics require native coordinate sequences")
    stats = ObservationStandardization(
        tuple(raw["means"]), tuple(raw["scales"]), raw["fitted_rows"]
    )
    if (
        len(stats.means) != 789
        or stats.fitted_rows != 29
        or not exact_json(raw["means"][21:], (0.5,) * 768)
        or not exact_json(raw["scales"][21:], (0.5,) * 768)
    ):
        raise ValueError("fixed range statistics or RGB suffix differ")
    settings = dict(
        phase_updates=8,
        phases=["warm", "new", "warm_return"],
        max_training_updates=24,
        promotion_calls=0,
        simulator_calls=0,
        probe_reads=0,
        final_reads=0,
        guard_reads=0,
    )
    progress = dict(
        update_attempts=24, updates_completed=24, replay_examples_completed=0, next_tick=48
    )
    if not exact_json(report.get("settings"), settings) or not exact_json(
        report.get("progress"), progress
    ):
        raise ValueError("fixed range settings/progress differ")
    sources = dict(
        warm=dict(episode_id="pick-cube-task-teacher-17", context="pick-cube", role="train"),
        new=dict(
            episode_id="pick-cube-task-teacher-19", context="pick-cube-train-19", role="train"
        ),
    )
    if not exact_json(report.get("source_episodes"), sources):
        raise ValueError("fixed range source episodes differ")
    work = report.get("work")
    expected_work = dict(
        fit_calls=1,
        fit_rows=29,
        fit_feature_values=609,
        fixed_range_dimensions=768,
        optimizer_updates=24,
        training_rows=704,
        unique_source_rows=59,
        repeated_training_rows=645,
        replay_budget_rows=0,
    )
    if type(work) is not dict or any(
        not exact_json(work.get(k), v) for k, v in expected_work.items()
    ):
        raise ValueError("fixed range fitting/training work differs")
    for name in ("events", "applied_updates"):
        if type(report.get(name)) is not list or len(report[name]) != 24:
            raise ValueError("fixed range requires24 events and paid receipts")
    examples = 0
    for index, (receipt, event) in enumerate(
        zip(report["applied_updates"], report["events"], strict=True)
    ):
        phase = "warm" if index < 8 else "new" if index < 16 else "warm_return"
        context = "new" if phase == "new" else "warm"
        examples += 30 if context == "new" else 29
        if type(receipt) is not dict or type(receipt.get("diagnostic")) is not dict:
            raise ValueError("fixed range receipt requires a typed diagnostic")
        diagnostic = receipt["diagnostic"]
        if diagnostic.keys() != {"definition", "value"} or diagnostic["definition"] != OBJECTIVE:
            raise ValueError("fixed range receipt objective differs")
        near(diagnostic["value"], diagnostic["value"])
        expected_receipt = dict(
            sample_id=f"mlp-batch-{index}",
            episode_id=sources[context]["episode_id"],
            event_id=f"mlp-label-{index}",
            actor_version="actor-0",
            learner_version="candidate-0",
            observed_at=2 * index,
            arrived_at=2 * index + 1,
            applied_at=2 * index + 1,
            update_number=index + 1,
            diagnostic=diagnostic,
        )
        expected_event = dict(
            index=index,
            phase=phase,
            context=context,
            observed_at=2 * index,
            arrived_at=2 * index + 1,
            deferred_exact=True,
            update_attempted=True,
            applied=[expected_receipt],
            success_validated=True,
            candidate_updates=index + 1,
            candidate_training_examples=examples,
        )
        if not exact_json(receipt, expected_receipt) or not exact_json(event, expected_event):
            raise ValueError("fixed range receipt/event identity, time or charge differs")
    points = report.get("checkpoints")
    if type(points) is not list or len(points) != 4:
        raise ValueError("fixed range requires four fixed endpoints")
    for point, updates, rows in zip(points, (0, 8, 16, 24), (0, 232, 472, 704), strict=True):
        expected = dict(
            updates=updates, training_examples=rows, state_exact=True, owners_exact=True
        )
        if type(point) is not dict or any(
            not exact_json(point.get(k), v) for k, v in expected.items()
        ):
            raise ValueError("fixed range endpoint counters/state differ")


def require_candidate(result):
    if result.report["complete"] is not True or result.candidate is None:
        raise ValueError("incomplete training releases no native candidate")
    state = result.candidate.snapshot_state()
    if not exact_json(asdict(state.policy), result.report["policy"]):
        raise ValueError("returned native candidate policy differs from report")
    if state.completed_updates != 24 or state.training_examples != 704:
        raise ValueError("returned native candidate counters differ from recipe")
    return state


def rollout(owner, teacher, seed, name, audit) -> None:
    before = owner.snapshot_state()
    row: dict[str, Any] = dict(
        seed=seed, attempted=True, returned=False, state_exact=False, qualified=False
    )
    audit["rollouts"].append(row)
    previous_argv = sys.argv
    try:
        sys.argv = ["frozen-mlp", "--visual-observation", "--output", str(stage / name)]
        code = smoke.main(learner=owner, train_seed=seed)
    finally:
        sys.argv = previous_argv
    row["returned"] = True
    row["exit_code"] = code
    if not _same_state(before, owner.snapshot_state()):
        raise ValueError("native rollout changed complete MLP owner")
    row["state_exact"] = True
    raw = trace_helpers.read_trace(stage / name)
    if code != 0:
        raise ValueError("native runtime did not complete")
    episode = trace_helpers.episode_from_trace(raw, teacher, seed)
    rows = len(episode.transitions)
    if not (raw["frozen_state_exact"] is raw["original_owner_exact"] is True):
        raise ValueError("native complete state checks did not pass")
    if (
        raw["source_updates"] != 24
        or raw["source_training_rows"] != 704
        or raw["optimizer_updates"] != 0
    ):
        raise ValueError("native inference changed source optimizer accounting")
    if not (
        raw["prediction_attempts"]
        == raw["prediction_returns"]
        == raw["validated_prediction_rows"]
        == rows
    ):
        raise ValueError("native prediction work is incomplete")
    if raw["validated_prediction_bytes"] != rows * 32:
        raise ValueError("native prediction payload differs")
    if raw["state_guard_scope"] != "private_fork_and_original_learner":
        raise ValueError("native state guard scope differs")
    visual = trace_helpers.visual_work(raw, rows)
    violations = sum(
        not -1 <= value <= 1 or not math.isfinite(value)
        for step in episode.transitions
        for value in step.action
    )
    if violations:
        raise ValueError("native trace has invalid bounded actions")
    row.update(
        qualified=True,
        sparse_return=raw["sparse_return"],
        any_success=raw["any_success"],
        final_success=raw["final_success"],
        steps=rows,
        terminated=episode.transitions[-1].terminated,
        truncated=episode.transitions[-1].truncated,
        action_bound_violations=violations,
        prediction_rows=rows,
        prediction_bytes=rows * 32,
        forward_dense_macs=rows * 50752,
        normalization_values=rows * 789,
        completed_control_physics_steps=raw["work"]["completed_control_physics_steps"],
        returned_frame_bytes=visual["returned_frame_bytes"],
        returned_feature_values=visual["returned_feature_values"],
        returned_feature_numeric_bytes=visual["returned_feature_numeric_bytes"],
        other_physical_constraints="unmeasured",
    )


def run_case(audit) -> None:
    baseline_path = stage.parent / "visual-mlp-native-20261019" / "rollout-audit.json"
    if baseline_path.stat().st_size > 64 * 1024:
        raise ValueError("accepted empirical native audit exceeds bound")
    baseline = json.loads(baseline_path.read_text(encoding="utf8"))
    if baseline["complete"] is not True or len(baseline["rollouts"]) != 2:
        raise ValueError("accepted empirical native audit is incomplete")
    for row, seed in zip(baseline["rollouts"], (17, 19), strict=True):
        if (
            type(row["seed"]) is not int
            or row["seed"] != seed
            or row["qualified"] is not True
            or type(row["sparse_return"]) not in (int, float)
            or row["sparse_return"] != 0.0
            or row["final_success"] is not False
        ):
            raise ValueError("accepted empirical native endpoint differs")
    audit["empirical_reference"] = str(baseline_path)
    prior_path = stage.parent / "rgb-range-normalization-20261019" / "case.json"
    if prior_path.stat().st_size > 256 * 1024:
        raise ValueError("accepted training report exceeds bound")
    accepted = json.loads(prior_path.read_text(encoding="utf8"))
    if accepted["complete"] is not True:
        raise ValueError("accepted recipe is incomplete")
    reference = accepted["range"]
    require_range_normalization(reference)
    # Reuse the same bounded38-value finiteness/schema checks before spending
    # reproduction work; the post-training comparison still checks real equality.
    verify_reproduction(reference, reference)
    raw = reference["policy"]["observation_standardization"]
    stats = ObservationStandardization(
        tuple(raw["means"]), tuple(raw["scales"]), raw["fitted_rows"]
    )
    warm = _read_teacher(
        stage.parent / "pick-cube-rgb-features-20261019" / "teacher-visual.json",
        17,
        visual_observation=True,
    )
    new = _read_teacher(
        stage.parent / "visual-context-return-20261019" / "teacher-b.json",
        19,
        visual_observation=True,
    )
    if (
        len(warm.transitions) != 29
        or len(new.transitions) != 30
        or warm.spec.observation_dim != 789
    ):
        raise ValueError("fixed visual TRAIN sources differ")
    audit["training_attempted"] = True
    result = run_continuous_learnability(
        warm, new, expected_standardization=stats, rgb_range_recipe=pick_cube_rgb_recipe()
    )
    audit["training_returned"] = True
    audit["training_progress"] = result.report["progress"]
    audit["training_applied_updates"] = result.report["applied_updates"]
    audit["training_work"] = result.report.get("work")
    write_json(stage / "training-report.json", result.report, 256 * 1024)
    if result.candidate is None:
        raise ValueError("incomplete training releases no native candidate")
    require_range_normalization(result.report)
    verify_reproduction(result.report, reference)
    audit["reproduction_passed"] = True
    owner = result.candidate
    final = require_candidate(result)
    if (
        final.completed_updates != 24
        or final.training_examples != 704
        or final.policy.observation_standardization != stats
    ):
        raise ValueError("returned native candidate differs from recipe")
    audit["training_work"] = result.report["work"]
    audit["policy"] = asdict(final.policy)
    rollout(owner, warm, 17, "a-rollout.json", audit)
    rollout(owner, new, 19, "b-rollout.json", audit)
    if not _same_state(final, owner.snapshot_state()):
        raise ValueError("both native episodes changed final candidate")
    audit["primary"] = [
        dict(
            seed=row["seed"],
            sparse_return=row["sparse_return"],
            final_success=row["final_success"],
            empirical_return=old["sparse_return"],
            empirical_final_success=old["final_success"],
            sparse_return_delta=row["sparse_return"] - old["sparse_return"],
            final_success_delta=int(row["final_success"]) - int(old["final_success"]),
        )
        for row, old in zip(audit["rollouts"], baseline["rollouts"], strict=True)
    ]
    audit.update(complete=True, final_full_state_exact=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() != stage / "policy-rollout.json":
        raise ValueError("native output must use this stage's fixed summary")
    for name in (
        "policy-rollout.json",
        "training-report.json",
        "rollout-audit.json",
        "a-rollout.json",
        "b-rollout.json",
    ):
        if (stage / name).exists():
            raise FileExistsError(f"existing native evidence: {name}")
    audit: dict[str, Any] = dict(
        complete=False,
        training_attempted=False,
        training_returned=False,
        reproduction_passed=False,
        rollouts=[],
        guard_reads=0,
        probe_reads=0,
        final_reads=0,
        promotion_calls=0,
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
    summary = {key: value for key, value in audit.items() if key not in ("policy", "training_work")}
    try:
        write_json(args.output, summary, 64 * 1024)
    except Exception as error:
        audit.update(complete=False, summary_write_error=f"{type(error).__name__}: {error}")
    write_json(stage / "rollout-audit.json", audit, 64 * 1024)
    print(
        json.dumps(
            {key: value for key, value in audit.items() if key not in ("policy", "training_work")}
        ),
        flush=True,
    )
    return 0 if audit["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
