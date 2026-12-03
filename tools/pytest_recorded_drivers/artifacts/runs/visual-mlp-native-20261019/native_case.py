"""ONE fixed recipe reproduction then existing frozen MLP TRAIN17/19 rollout."""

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
    prior_path = stage.parent / "visual-mlp-learnability-20261019" / "case.json"
    if prior_path.stat().st_size > 256 * 1024:
        raise ValueError("accepted training report exceeds bound")
    accepted = json.loads(prior_path.read_text(encoding="utf8"))
    if accepted["complete"] is not True:
        raise ValueError("accepted recipe is incomplete")
    reference = accepted["sequence"]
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
    result = run_continuous_learnability(warm, new, expected_standardization=stats)
    audit["training_returned"] = True
    audit["training_progress"] = result.report["progress"]
    write_json(stage / "training-report.json", result.report, 256 * 1024)
    if result.candidate is None:
        raise ValueError("incomplete training releases no native candidate")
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
