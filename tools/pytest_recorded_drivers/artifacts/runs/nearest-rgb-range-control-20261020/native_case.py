"""One fixed RGB-range nearest correction case against an accepted saved control."""

from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

from scripts.diagnose_learned_robot_control import _episode
from scripts.maniskill_continuous_smoke import _same_state, run_corrective_adaptation
from src.adapters.numpy_nearest_continuous_bc import (
    NearestContinuousBCPolicy,
    NumpyNearestContinuousBCLearner,
)
from src.adapters.numpy_continuous_bc import fit_training_standardization
from src.core.pick_cube_rgb_features import pick_cube_rgb_recipe
from src.core.pick_cube_rgb_standardization import DEFINITION
from src.core.observation_standardization import ObservationStandardization

STAGE = Path(__file__).resolve().parent
TEACHER = Path("artifacts/runs/pick-cube-rgb-features-20261019/teacher-visual.json")
POLICY = Path("artifacts/runs/visual-context-return-20261019/policy-rollout.json")
CONTROL = Path("artifacts/runs/nearest-corrective-adaptation-20261020/native-result.json")
METRICS = ("sparse_return", "any_success", "final_success")
VIEW_NAMES = ("b_before", "a_after", "b_after")


def range_statistics(stats) -> ObservationStandardization:
    original = ObservationStandardization(
        tuple(stats["means"]), tuple(stats["scales"]), stats["fitted_rows"]
    )
    if len(original.means) != 789 or original.fitted_rows != 29:
        raise ValueError("range control requires the original A29 RGB789 statistics")
    return ObservationStandardization(
        original.means[:21] + (0.5,) * 768, original.scales[:21] + (0.5,) * 768, 29
    )


def validate_control(control, metadata) -> dict[str, Any]:
    """Own the accepted empirical readout; no model/archive reconstruction."""
    pipeline = control["pipeline"]
    update = pipeline["update"]
    counters = (
        pipeline["source_updates"],
        pipeline["source_training_rows"],
        update["progress"]["updates_completed"],
    )
    if (
        control["complete"] is not True
        or control["source_unchanged"] is not True
        or pipeline["complete"] is not True
        or pipeline["source_state_exact"] is not True
        or update["complete"] is not True
        or any(type(value) is not int for value in counters)
        or pipeline["source_updates"] != 1
        or pipeline["source_training_rows"] != 29
        or pipeline["update"]["policy"] != metadata
        or pipeline["update"]["protocol_id"] != "nearest_continuous_correction_1_v1"
        or pipeline["update"]["progress"]["updates_completed"] != 1
        or any(
            type(pipeline[key]) is not int or pipeline[key] != 0
            for key in ("guard_reads", "probe_reads", "final_reads", "promotion_calls")
        )
        or control["producer"] != dict(python="3.12.3", numpy="1.26.4")
    ):
        raise ValueError("saved empirical nearest control binding differs")
    views = (pipeline["collection"], *pipeline["rollouts"])
    if (
        len(views) != 3
        or tuple(v["seed"] for v in views) != (19, 17, 19)
        or any(v["complete"] is not True or type(v["seed"]) is not int for v in views)
    ):
        raise ValueError("saved empirical control sequence differs")
    for key in METRICS:
        if tuple(v[key] for v in views) != (0, 1, 0):
            raise ValueError("saved empirical endpoints differ from accepted control")
        if (
            control["metrics"]["b_after_minus_before"][key] != 0
            or control["metrics"]["a_reference_minus_after"][key] != 0
        ):
            raise ValueError("saved empirical signed metrics differ")
    owned = deepcopy(
        dict(
            metrics=control["metrics"],
            work=control["work"],
            views={
                name: {key: view[key] for key in METRICS}
                for name, view in zip(VIEW_NAMES, views, strict=True)
            },
        )
    )
    json.dumps(owned, allow_nan=False)
    return owned


def report_comparison(metrics, views, control) -> dict[str, Any]:
    return dict(
        metric_delta={
            group: {key: metrics[group][key] - control["metrics"][group][key] for key in METRICS}
            for group in ("b_after_minus_before", "a_reference_minus_after")
        },
        endpoint_delta={
            name: {key: views[name][key] - control["views"][name][key] for key in METRICS}
            for name in VIEW_NAMES
        },
        directions="range minus empirical: B gain higher favorable; A retention loss lower favorable; raw endpoint higher favorable",
        qualification="fixed TRAIN recipe comparison; different trajectories/labels/work, not matched compute or generalized/causal benefit",
    )


def measure_peak_rss() -> int:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def read(path):
    with path.open("rb") as handle:
        raw = handle.read(8 * 1024**2 + 1)
    if len(raw) > 8 * 1024**2:
        raise ValueError("accepted input exceeds 8 MiB")
    return json.loads(raw)


def main() -> int:
    if (STAGE / "native-case").exists() or (STAGE / "native-result.json").exists():
        raise ValueError("one-use native outputs already exist")
    if sys.version_info[:3] != (3, 12, 3) or np.__version__ != "1.26.4":
        raise ValueError("native pilot requires the frozen producer environment")
    if any(
        os.environ.get(key) != "1"
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LP_NUM_THREADS")
    ):
        raise ValueError("native pilot requires four declared one-thread variables")
    result: dict[str, Any] = dict(
        complete=False,
        model_initializations_attempted=0,
        model_initializations_completed=0,
        setup_append_attempts=0,
        setup_append_returns=0,
        model_rng_draws=0,
        statistics_fits_attempted=0,
        statistics_fits_completed=0,
        fits=0,
        optimizer_updates=0,
        gradients=0,
        pipeline=None,
    )
    try:
        teacher, prior, control = read(TEACHER), read(POLICY), read(CONTROL)
        if (
            teacher["qualified"] is not True
            or teacher["role"] != "train"
            or type(teacher["seed"]) is not int
            or teacher["seed"] != 17
            or prior["complete"] is not True
            or prior["role"] != "train"
        ):
            raise ValueError("accepted TRAIN teacher/policy metadata differs")
        episode = _episode(teacher["candidate_episode"])
        metadata = prior["learner_policy"]
        if (
            episode.role != "train"
            or episode.spec.observation_dim != 789
            or len(episode.transitions) != 29
            or json.dumps(asdict(episode.spec), sort_keys=True)
            != json.dumps(metadata["spec"], sort_keys=True)
            or metadata["training_role"] != "train"
            or metadata["max_prototypes"] != 256
        ):
            raise ValueError("accepted fixed A29 nearest policy differs")
        stats = metadata["observation_standardization"]
        if stats["fitted_rows"] != 29:
            raise ValueError("only the original A29 fitted statistics may be reused")
        result["control"] = validate_control(control, metadata)
        expected = range_statistics(stats)
        result["statistics_fits_attempted"] = 1
        transform = fit_training_standardization(episode, rgb_range_recipe=pick_cube_rgb_recipe())
        result["statistics_fits_completed"] = 1
        result["fits"] = 1
        if transform != expected:
            raise ValueError("range fit differs from original prefix and fixed sensor range")
        policy = NearestContinuousBCPolicy(
            episode.spec,
            transform,
            256,
            "train",
        )
        result["model_initializations_attempted"] = 1
        source = NumpyNearestContinuousBCLearner(policy)
        result["model_initializations_completed"] = 1
        result["setup_append_attempts"] = 1
        diagnostic = source.train_episode(episode)
        result["setup_append_returns"] = 1
        if diagnostic.value != 29 or source.snapshot_state().training_examples != 29:
            raise ValueError("A-only prototype setup differs")
        original = source.snapshot_state()
        result["setup"] = dict(
            rows=29,
            normalization_rows=29,
            normalization_coordinates=29 * 789,
            fit_calls=1,
            fitted_rows=29,
            fitted_coordinates=29 * 21,
            normalization_definition=DEFINITION,
            prefix_control_statistics=str(POLICY),
            released_teacher=str(TEACHER),
            prototype_numeric_bytes=29 * (789 + 4) * 8,
        )
        pipeline = run_corrective_adaptation(
            source, output_directory=STAGE / "native-case", visual_observation=True
        )
        # Retain the paid pipeline report before any quality/resource checks.
        result["pipeline"] = pipeline
        final_source = source.snapshot_state()
        result["source_unchanged"] = _same_state(original, final_source)
        if pipeline["complete"] is not True or pipeline["source_state_exact"] is not True:
            raise ValueError("native correction pipeline incomplete")
        before = pipeline["collection"]
        after_a, after_b = pipeline["rollouts"]
        update = pipeline["update"]
        rows = before["steps"]
        if (
            not 1 <= rows <= 50
            or after_a["seed"] != 17
            or after_b["seed"] != 19
            or update["progress"]["updates_completed"] != 1
            or update["work"]["training_rows"] != rows
            or update["work"]["optimizer_updates"] != 0
            or update["work"]["source_prototypes"] != 29
            or update["work"]["candidate_prototypes"] != 29 + rows
            or update["policy"] != asdict(policy)
            or final_source.completed_updates != 1
            or final_source.training_examples != 29
            or result["source_unchanged"] is not True
            or any(
                pipeline[key] != 0
                for key in ("guard_reads", "probe_reads", "final_reads", "promotion_calls")
            )
        ):
            raise ValueError("native fixed sequence/charge differs")
        views = (before, after_a, after_b)
        controls = sum(item["steps"] for item in views)
        predictions = sum(item["nearest_work"]["nearest_prediction_returns"] for item in views)
        distances = sum(
            item["nearest_work"]["nearest_distance_candidates_completed"] for item in views
        )
        coordinates = sum(
            item["nearest_work"]["nearest_distance_feature_values_completed"] for item in views
        )
        if controls > 150 or predictions != controls or distances > 9350 or coordinates > 7377150:
            raise ValueError("native controls/distance work exceeds declared limits")
        keys = ("sparse_return", "any_success", "final_success")
        result["metrics"] = dict(
            b_after_minus_before={key: after_b[key] - before[key] for key in keys},
            a_reference_minus_after={key: 1 - after_a[key] for key in keys},
            qualification="accepted A-only return1 reference reused; fixed TRAIN resets only",
        )
        result["comparison"] = report_comparison(
            result["metrics"], dict(zip(VIEW_NAMES, views, strict=True)), result["control"]
        )
        result["work"] = dict(
            model_initializations=1,
            model_rng_draws=0,
            fits=1,
            fitted_rows=29,
            fitted_coordinates=29 * 21,
            prototype_appends=2,
            training_rows=29 + rows,
            normalization_rows=29 + rows + predictions,
            normalization_coordinates=(29 + rows + predictions) * 789,
            predictions=predictions,
            distance_candidates=distances,
            distance_feature_values=coordinates,
            controls=controls,
            known_control_physics_steps=5 * controls,
            correction_labels=rows,
            maximum_candidate_prototypes=29 + rows,
        )
        result["complete"] = True
    except Exception as error:
        result.update(complete=False, error=f"{type(error).__name__}: {error}")
    result["producer"] = dict(python=sys.version.split()[0], numpy=np.__version__)
    result["maximum_self_rss_bytes"] = measure_peak_rss()
    if result["maximum_self_rss_bytes"] > 2 * 1024**3:
        result.update(complete=False, resource_error="self peak RSS exceeds 2 GiB")
    if sum(p.stat().st_size for p in STAGE.rglob("*") if p.is_file()) > 15 * 1024**2:
        result.update(
            complete=False, resource_error="stage payload before final output exceeds 15 MiB"
        )
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "pipeline"}, allow_nan=False
        ),
        flush=True,
    )
    with (STAGE / "native-result.json").open("x", encoding="utf8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
