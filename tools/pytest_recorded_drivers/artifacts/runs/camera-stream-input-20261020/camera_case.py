"""Fixed missing-camera continuation of the accepted cumulative TRAIN curve.

Fresh paid source setup, one birth budget and three delayed releases. Earlier
mass/lighting native endpoints are reused; only the camera boundary and old-task
returns run here. All five scores, failures and sampled constraints are retained.
"""

from copy import deepcopy
from dataclasses import asdict
import importlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from time import monotonic
import traceback
from typing import Any

from scripts import maniskill_continuous_smoke as smoke
from scripts.run_native_stream_demo import (
    _read_camera_teacher,
    _read_lighting_teacher,
    _read_mass_teacher,
    _read_teacher,
)
from src.adapters.continuous_stream_demo import run_continuous_demo
from src.adapters.continuous_stream_sequence import _owned_state
from src.core.pick_cube_camera_context import camera_context_recipe, pick_cube_camera_context
from src.core.pick_cube_lighting_context import pick_cube_lighting_context
from src.core.pick_cube_mass_context import pick_cube_mass_context
from src.core.pick_cube_rgb_features import pick_cube_rgb_recipe

prior = importlib.import_module("artifacts.runs.continuous-context-sequence-20261020.native_case")
STAGE = Path(__file__).resolve().parent


def stage_bytes():
    return sum(path.stat().st_size for path in STAGE.rglob("*") if path.is_file())


def preflight():
    if sys.version_info[:3] != (3, 12, 3) or version("numpy") != "1.26.4":
        raise ValueError("camera case requires pinned Python3.12.3/NumPy1.26.4")
    if any(
        os.environ.get(key) != "1"
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LP_NUM_THREADS")
    ):
        raise ValueError("camera case requires four thread environments set to1")
    if os.environ.get("VK_ICD_FILENAMES") != "/usr/share/vulkan/icd.d/lvp_icd.json":
        raise ValueError("camera case requires the frozen lavapipe producer")
    if (STAGE / "camera-native-result.json").exists() or list(STAGE.glob("camera-readout-*.json")):
        raise ValueError("one-use camera outputs already exist; no work admitted")
    if stage_bytes() > 16 * 1024**2:
        raise ValueError("camera stage exceeds16MiB before work")


def validate_target(raw, returned, teacher, options, metadata):
    summary = prior.validate_rollout(raw, returned, teacher, options)
    camera = options.get("camera_context")
    recipe = pick_cube_rgb_recipe() if camera is None else camera_context_recipe(camera)
    if raw["observation_recipe"] != json.loads(json.dumps(asdict(recipe))):
        raise ValueError("readout differs from its complete declared camera recipe")
    if camera is not None:
        if raw.get("camera_context") != asdict(camera):
            raise ValueError("readout differs from its qualified camera context")
    elif raw.get("camera_context") is not None:
        raise ValueError("old-task readout unexpectedly carries camera drift")
    for key in ("mass_readback", "lighting_readback"):
        if key in metadata and raw.get(key) != json.loads(json.dumps(metadata[key])):
            raise ValueError("readout intervention differs from qualified teacher readback")
    if raw["episode"]["transitions"][0]["observation"] != list(teacher.transitions[0].observation):
        raise ValueError("readout reset differs from the fixed qualified TRAIN start")
    return summary


def load_records(audit):
    runs = STAGE.parent
    warm = _read_teacher(
        runs / "pick-cube-rgb-features-20261019/teacher-visual.json", 17, visual_observation=True
    )
    mass, mass_metadata = _read_mass_teacher(
        runs / "continuous-context-sequence-20261020/teacher-mass-rgb.json",
        visual_observation=True,
    )
    lighting, lighting_metadata = _read_lighting_teacher(
        runs / "lighting-context-return-20261019/teacher-b.json",
        visual_observation=True,
    )
    camera, camera_metadata = _read_camera_teacher(
        runs / "camera-context-return-20261019/teacher-b.json",
        visual_observation=True,
    )
    records = warm, mass, lighting, camera
    if any(len(item.transitions) != 29 for item in records):
        raise ValueError("fixed source29 counts changed before any learner work")
    preceding = prior.read_bounded(runs / "continuous-context-sequence-20261020/native-result.json")
    if preceding["complete"] is not True:
        raise ValueError("preceding cumulative evidence is incomplete")
    audit["source_rows"] = [29] * 4
    audit["historical_acquisition"] = dict(
        mass=mass_metadata, lighting=lighting_metadata, camera=camera_metadata
    )
    audit["reused_native_curve"] = "continuous-context-sequence-20261020/native-result.json"
    if len(preceding["readouts"]) != 8:
        raise ValueError("accepted historical curve no longer has its eight recorded points")
    audit["reused_native_points"] = [
        dict(
            origin="continuous-context-sequence-20261020/" + point["path"],
            historical_not_new_work=True,
            target=point["target"],
            checkpoint=point["checkpoint"],
            controls=point["summary"]["rows"],
            sparse_return=point["summary"]["sparse_return"],
            any_success=point["summary"]["any_success"],
            final_success=point["summary"]["final_success"],
            violating_samples=point["summary"]["joint_position_summary"]["violating_samples"],
        )
        for point in preceding["readouts"]
    ]
    targets = dict(
        A=(warm, {}, {}),
        mass=(mass, {"mass_context": pick_cube_mass_context()}, mass_metadata),
        lighting=(lighting, {"lighting_context": pick_cube_lighting_context()}, lighting_metadata),
        camera=(camera, {"camera_context": pick_cube_camera_context()}, camera_metadata),
    )
    return records, targets, preceding["stream"]["policy"]


def run_case(audit):
    records, targets, accepted_policy = load_records(audit)
    retained: list[tuple[Path, dict[str, Any]]] = []

    def observer(readout, checkpoint):
        if checkpoint["packet_index"] != 2:
            return dict(readouts=[], native_controls=0)
        phase = checkpoint["phase"]
        if phase not in ("before_release", "after_release"):
            raise ValueError("camera readout requires its fixed before/after checkpoint")
        expected = prior.checkpoint_state(readout)
        expected_rows, expected_updates, expected_tick = (
            (87, 3, 6) if phase == "before_release" else (116, 4, 8)
        )
        if (
            expected.training_examples != expected_rows
            or expected.completed_updates != expected_updates
            or checkpoint["tick"] != expected_tick
        ):
            raise ValueError("camera checkpoint differs from its fixed paid prefix")
        if json.loads(json.dumps(asdict(expected.policy))) != accepted_policy:
            raise ValueError("frozen A policy differs from accepted cumulative prefix")
        selected = ["camera"] if phase == "before_release" else ["camera", "mass", "lighting", "A"]
        observed = []
        for target in selected:
            for path, raw in retained:
                if prior.read_bounded(path) != raw:
                    raise ValueError("preceding paid camera readout changed before more work")
            _owned_state(readout, expected)
            teacher, options, metadata = targets[target]
            path = STAGE / f"camera-readout-{len(audit['readouts'])}-{target}.json"
            record = dict(
                path=path.name,
                checkpoint=deepcopy(checkpoint),
                target=target,
                attempted=True,
                returned=False,
                validated=False,
            )
            audit["readouts"].append(record)
            outcome = smoke.run_frozen_rollout(
                path,
                learner=readout,
                train_seed=17,
                visual_observation=True,
                monitor_joint_positions=True,
                **options,
            )
            record["returned"] = True
            record["paid_return"] = {
                key: deepcopy(outcome.report[key])
                for key in (
                    "work",
                    "visual_work",
                    "prediction_attempts",
                    "prediction_returns",
                    "sparse_return",
                    "any_success",
                    "final_success",
                    "joint_position_work",
                )
                if key in outcome.report
            }
            raw = prior.read_bounded(path)
            retained.append((path, raw))
            record["summary"] = validate_target(raw, outcome.report, teacher, options, metadata)
            _owned_state(readout, expected)
            record["validated"] = True
            observed.append(dict(target=target, path=path.name, summary=record["summary"]))
        return dict(readouts=observed)

    warm, mass, lighting, camera = records
    audit["stream"] = run_continuous_demo(
        warm, mass, additional_episodes=(lighting, camera), checkpoint_observer=observer
    )
    if audit["stream"]["complete"] is not True:
        raise ValueError("camera stream refused: " + str(audit["stream"].get("error")))
    if len(audit["readouts"]) != 5:
        raise ValueError("fixed five-readout camera schedule changed")
    audit["complete"] = True


def main():
    audit: dict[str, Any] = dict(
        protocol_id="cumulative_camera_return_v1", complete=False, readouts=[], source_rows=[]
    )
    started = monotonic()
    try:
        preflight()
        audit["producer"] = dict(
            python=sys.version.split()[0],
            numpy=version("numpy"),
            threads=1,
            vulkan=os.environ["VK_ICD_FILENAMES"],
        )
        run_case(audit)
    except Exception as error:
        audit.update(
            complete=False,
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
    audit["elapsed_seconds"] = monotonic() - started
    audit["self_peak_rss_bytes"] = prior.peak_rss_bytes()
    if audit["self_peak_rss_bytes"] > 2 * 1024**3:
        audit.update(complete=False, resource_error="self peak RSS exceeded2GiB postcondition")
    audit["stage_bytes_before_final"] = stage_bytes()
    if (
        audit["stage_bytes_before_final"] + len(json.dumps(audit, allow_nan=False).encode())
        > 16 * 1024**2
    ):
        audit.update(complete=False, resource_error="stage exceeded16MiB postcondition")
    print(json.dumps({key: value for key, value in audit.items() if key != "stream"}))
    prior.write_new(STAGE / "camera-native-result.json", audit)
    return 0 if audit["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
