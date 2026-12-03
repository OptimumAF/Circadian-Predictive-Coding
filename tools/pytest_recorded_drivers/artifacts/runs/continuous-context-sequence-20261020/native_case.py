"""One fixed cumulative RGB TRAIN A/mass/lighting/A case, no new runner."""

from dataclasses import asdict
from copy import deepcopy
import json
from pathlib import Path
import os
import sys
from time import monotonic
import traceback
from typing import Any

from scripts import maniskill_continuous_smoke as smoke
from scripts.run_native_stream_demo import (
    _read_lighting_teacher,
    _read_mass_teacher,
    _read_teacher,
)
from src.adapters.continuous_stream_demo import run_continuous_demo
from src.adapters.continuous_stream_sequence import _owned_state
from src.adapters.numpy_nearest_continuous_bc import _snapshot
from src.core.continuous_demonstration import ContinuousEpisode, ContinuousTransition
from src.core.pick_cube_lighting_context import pick_cube_lighting_context
from src.core.pick_cube_mass_context import pick_cube_mass_context
from src.infra.maniskill_task_teacher import collect_task_teacher

STAGE = Path(__file__).resolve().parent


def write_new(path, value):
    payload = json.dumps(value, allow_nan=False).encode("utf8")
    if len(payload) > 4 * 1024**2:
        raise ValueError("case receipt exceeds4MiB")
    with path.open("xb") as handle:
        handle.write(payload)


def read_bounded(path):
    with path.open("rb") as handle:
        payload = handle.read(4 * 1024**2 + 1)
    if len(payload) > 4 * 1024**2:
        raise ValueError("retained receipt exceeds4MiB")
    result = json.loads(payload)
    json.dumps(result, allow_nan=False)
    return result


def peak_rss_bytes():
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def stage_bytes():
    return sum(path.stat().st_size for path in STAGE.rglob("*") if path.is_file())


def checkpoint_state(readout):
    return _snapshot(readout._state, readout._policy)


def preflight():
    import numpy as np

    if sys.version_info[:3] != (3, 12, 3) or np.__version__ != "1.26.4":
        raise ValueError("case requires the frozen Linux Python3.12.3/NumPy1.26.4 producer")
    if any(
        os.environ.get(name) != "1"
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LP_NUM_THREADS")
    ):
        raise ValueError("case requires four declared thread environments set to1")
    if os.environ.get("VK_ICD_FILENAMES") != "/usr/share/vulkan/icd.d/lvp_icd.json":
        raise ValueError("case requires the declared software Vulkan producer")
    if (
        (STAGE / "native-result.json").exists()
        or (STAGE / "teacher-mass-rgb.json").exists()
        or list(STAGE.glob("readout-*.json"))
    ):
        raise ValueError("one-use native destinations already exist; no new work admitted")
    if stage_bytes() > 24 * 1024**2:
        raise ValueError("stage exceeds24MiB before native work")


def validate_rollout(raw, returned, teacher, options):
    if (
        raw != json.loads(json.dumps(returned, allow_nan=False))
        or raw["complete"] is not True
        or raw.get("error") is not None
    ):
        raise ValueError("native readout incomplete or retained output changed")
    expected_context = teacher.context
    if raw["seed"] != 17 or type(raw["seed"]) is not int or raw["role"] != "train":
        raise ValueError("native TRAIN reset binding changed")
    if raw["context"] != expected_context or raw["episode"]["context"] != expected_context:
        raise ValueError("native readout context changed")
    if raw["episode"]["spec"] != json.loads(json.dumps(asdict(teacher.spec))):
        raise ValueError("native readout feature/action spec changed")
    value = raw["episode"]
    if value["role"] != "train":
        raise ValueError("native episode requires TRAIN role")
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
    rows = len(episode.transitions)
    if raw["visual_recipe_exact"] is not True or any(
        not 0 <= pixel <= 1
        for item in episode.transitions
        for observation in (item.observation, item.next_observation)
        for pixel in observation[21:]
    ):
        raise ValueError("native RGB observation recipe or bounds changed")
    if not 1 <= rows <= 50 or any(item.reward not in (0, 1) for item in episode.transitions):
        raise ValueError("native sparse task endpoints changed")
    if (
        raw["sparse_return"] != sum(item.reward for item in episode.transitions)
        or raw["final_success"] is not (episode.transitions[-1].reward == 1)
        or raw["any_success"] is not any(item.reward == 1 for item in episode.transitions)
    ):
        raise ValueError("native endpoints differ from retained transitions")
    if (
        raw["joint_position_exact"] is not True
        or raw["joint_position_summary"]["samples"] != rows + 1
    ):
        raise ValueError("sampled position constraint evidence incomplete")
    if raw["frozen_state_exact"] is not True or raw["original_owner_exact"] is not True:
        raise ValueError("native readout changed its detached learner")
    for name in ("mass_context", "lighting_context"):
        expected = options.get(name)
        if expected is not None:
            if raw[name + "_exact"] is not True or raw[name] != asdict(expected):
                raise ValueError("native intervention binding changed")
    if (
        raw["work"]["completed_steps"] != rows
        or raw["work"]["completed_control_physics_steps"] != rows * 5
    ):
        raise ValueError("native work differs from retained controls")
    return dict(
        rows=rows,
        sparse_return=raw["sparse_return"],
        final_success=raw["final_success"],
        any_success=raw["any_success"],
        work=raw["work"],
        visual_work=raw["visual_work"],
        joint_position_summary=raw["joint_position_summary"],
        joint_position_work=raw["joint_position_work"],
        prediction_attempts=raw["prediction_attempts"],
        prediction_returns=raw["prediction_returns"],
        distance_candidates=raw["nearest_distance_candidates_completed"],
        distance_feature_values=raw["nearest_distance_feature_values_completed"],
    )


def run_case(audit):
    warm = _read_teacher(
        STAGE.parent / "pick-cube-rgb-features-20261019/teacher-visual.json",
        17,
        visual_observation=True,
    )
    lighting, lighting_metadata = _read_lighting_teacher(
        STAGE.parent / "lighting-context-return-20261019/teacher-b.json",
        visual_observation=True,
    )
    if len(warm.transitions) != 29 or len(lighting.transitions) != 29:
        raise ValueError("frozen saved teacher sizes changed before new collection")
    audit["saved_lighting"] = lighting_metadata
    audit["teacher_attempts"] = 1
    result = collect_task_teacher(visual_observation=True, mass_context=pick_cube_mass_context())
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
    write_new(STAGE / "teacher-mass-rgb.json", raw)  # returned work precedes qualification
    if raw["qualified"] is not True:
        raise ValueError("RGB mass teacher did not qualify; no learner admitted")
    mass, metadata = _read_mass_teacher(STAGE / "teacher-mass-rgb.json", visual_observation=True)
    audit["new_mass"] = metadata
    audit["source_rows"] = [len(item.transitions) for item in (warm, mass, lighting)]
    if audit["source_rows"][0] != 29 or audit["source_rows"][2] != 29:
        raise ValueError("frozen saved teacher sizes changed")
    retained = [(STAGE / "teacher-mass-rgb.json", json.loads(json.dumps(raw, allow_nan=False)))]
    targets: dict[str, tuple[ContinuousEpisode, dict[str, Any]]] = dict(
        A=(warm, {}),
        mass=(mass, {"mass_context": pick_cube_mass_context()}),
        lighting=(lighting, {"lighting_context": pick_cube_lighting_context()}),
    )

    def observer(readout, checkpoint):
        expected_state = checkpoint_state(readout)
        phase, index = checkpoint["phase"], checkpoint["packet_index"]
        selected = ["A"] if phase == "warm" else ["mass" if index == 0 else "lighting"]
        if phase == "after_release":
            selected += ["A"] if index == 0 else ["mass", "A"]
        observed = []
        for target in selected:
            for path, expected in retained:
                if read_bounded(path) != expected:
                    raise ValueError("preceding native receipt changed before more work")
            _owned_state(readout, expected_state)
            teacher, options = targets[target]
            path = STAGE / f"readout-{len(audit['readouts'])}-{target}.json"
            record = dict(
                path=path.name,
                checkpoint=checkpoint.copy(),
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
            raw_trace = read_bounded(path)
            retained.append((path, raw_trace))
            record["summary"] = validate_rollout(raw_trace, outcome.report, teacher, options)
            binding = (
                (metadata, "mass_readback")
                if target == "mass"
                else (lighting_metadata, "lighting_readback")
                if target == "lighting"
                else None
            )
            if binding is not None and raw_trace[binding[1]] != json.loads(
                json.dumps(binding[0][binding[1]], allow_nan=False)
            ):
                raise ValueError("native intervention readback differs from its qualified teacher")
            _owned_state(readout, expected_state)
            record["validated"] = True
            observed.append(dict(target=target, path=path.name, summary=record["summary"]))
        return dict(readouts=observed)

    audit["stream"] = run_continuous_demo(
        warm, mass, additional_episodes=(lighting,), checkpoint_observer=observer
    )
    if audit["stream"]["complete"] is not True:
        raise ValueError("cumulative stream refused: " + str(audit["stream"].get("error")))
    if len(audit["readouts"]) != 8:
        raise ValueError("native checkpoint schedule changed")
    audit["complete"] = True


def main():
    audit: dict[str, Any] = dict(
        protocol_id="continuous_rgb_context_sequence_v1",
        complete=False,
        teacher_attempts=0,
        teacher_returns=0,
        readouts=[],
        source_rows=[],
    )
    started = monotonic()
    try:
        preflight()
        audit["producer"] = dict(
            python=sys.version.split()[0],
            numpy="1.26.4",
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
    audit["self_peak_rss_bytes"] = peak_rss_bytes()
    if audit["self_peak_rss_bytes"] > 2 * 1024**3:
        audit.update(complete=False, resource_error="self peak RSS exceeded2GiB postcondition")
    audit["stage_bytes_before_final"] = stage_bytes()
    if (
        audit["stage_bytes_before_final"] + len(json.dumps(audit, allow_nan=False).encode("utf8"))
        > 24 * 1024**2
    ):
        audit.update(complete=False, resource_error="stage exceeded24MiB postcondition")
    print(json.dumps({key: value for key, value in audit.items() if key != "stream"}))
    write_new(STAGE / "native-result.json", audit)
    return 0 if audit["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
