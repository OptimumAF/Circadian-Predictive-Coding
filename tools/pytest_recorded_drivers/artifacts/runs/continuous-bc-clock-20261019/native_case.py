"""One explicitly selected frozen clock final256 TRAIN-context native case."""

import argparse
from dataclasses import asdict
import faulthandler
import importlib
import json
from pathlib import Path
import sys
import traceback
from typing import Any, cast

import numpy as np

from scripts import maniskill_continuous_smoke as smoke
from src.adapters.numpy_continuous_bc import (
    ContinuousBCPolicy,
    ContinuousBCSnapshot,
    NumpyContinuousBCLearner,
)
from src.core.continuous_bc import Parameters
from src.core.continuous_demonstration import ContinuousEpisode, copy_continuous_episode
from src.core.continuous_episode_clock import EpisodeClock, clock_spec
from src.core.observation_standardization import ObservationStandardization

saved = importlib.import_module("artifacts.runs.continuous-bc-residuals-20261019.diagnose_saved")
stage = Path(__file__).resolve().parent
source = stage


def restore_final(episode, method):
    if type(method) is not str or method not in ("zero", "elapsed"):
        raise ValueError("method must be exactly zero or elapsed")
    if type(episode) is not ContinuousEpisode or episode.role != "train":
        raise ValueError("native case requires a complete TRAIN source episode")
    owned = copy_continuous_episode(episode)
    path = source / "train-comparison.json"
    assert path.stat().st_size <= 512 * 1024
    experiment = json.loads(path.read_text())
    assert (
        experiment["complete"] is True and experiment["initial_arrays_and_counters_exact"] is True
    )
    matches = [item for item in experiment["methods"] if item["method"] == method]
    assert len(matches) == 1
    metadata = matches[0]
    assert metadata["complete"] is True
    assert len(metadata["checkpoints"]) == 4
    assert [item["total_updates"] for item in metadata["checkpoints"]] == [0, 64, 128, 256]
    assert all(item["full_state_exact"] is True for item in metadata["checkpoints"])
    recipe = EpisodeClock(**metadata["clock_recipe"])
    assert recipe == EpisodeClock(50, method == "elapsed")
    assert metadata["final_updates"] == 256 and metadata["final_training_rows"] == 7424
    assert metadata["state_file"] == f"{method}-256-state.npz"
    value = metadata["policy"]["observation_standardization"]
    transform = ObservationStandardization(
        tuple(value["means"]), tuple(value["scales"]), value["fitted_rows"]
    )
    assert transform.fitted_rows == 29
    policy = ContinuousBCPolicy(
        clock_spec(owned.spec, recipe), observation_standardization=transform
    )
    declared_policy = dict(metadata["policy"])
    declared_policy.setdefault("binary_gripper_axis", None)
    assert declared_policy == json.loads(json.dumps(asdict(policy)))
    path = source / f"{method}-256-state.npz"
    assert path.stat().st_size <= 1024**2
    with np.load(path, allow_pickle=False) as arrays:
        assert set(arrays.files) == {f"{prefix}{i}" for prefix in ("p", "v") for i in range(4)}
        parameters = cast(Parameters, tuple(arrays[f"p{i}"].copy() for i in range(4)))
        velocity = cast(Parameters, tuple(arrays[f"v{i}"].copy() for i in range(4)))
    model = NumpyContinuousBCLearner(policy)
    model.restore_state(ContinuousBCSnapshot(policy, parameters, velocity, 256, 7424))
    return model, recipe


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("zero", "elapsed"), required=True)
    args = parser.parse_args()
    audit_path = args.output.with_name("rollout-audit.json")
    with audit_path.open("x", encoding="utf8") as handle:
        audit: dict[str, Any] = dict(complete=False, runtime_attempts=0, runtime_returns=0)
        previous = sys.argv
        try:
            faulthandler.enable()
            teacher, _ = saved.load_training()
            model, recipe = restore_final(teacher, args.method)
            audit["method"] = args.method
            audit["clock_recipe"] = asdict(recipe)
            before = model.snapshot_state()
            sys.argv = ["maniskill_continuous_smoke", "--output", str(args.output)]
            print(f"TRAIN {args.method} clock frozen256 rollout=attempt seed=17", flush=True)
            audit["runtime_attempts"] = 1
            code = smoke.main(learner=model, observation_clock=recipe)
            audit["runtime_returns"] = 1
            audit["runtime_exit_code"] = code
            audit["original_full_state_exact"] = saved.same_state(before, model.snapshot_state())
            assert audit["original_full_state_exact"]
            assert args.output.stat().st_size <= 1024**2
            result = json.loads(args.output.read_text())
            assert code == 0 and result["complete"] is True
            assert result["role"] == "train" and result["seed"] == 17
            assert result["source_updates"] == 256 and result["source_training_rows"] == 7424
            assert result["frozen_state_exact"] is True and result["original_owner_exact"] is True
            episode = result["episode"]
            assert episode["role"] == "train"
            assert episode["spec"] == json.loads(json.dumps(asdict(teacher.spec)))
            audit["initial_train_observation_exact"] = episode["transitions"][0][
                "observation"
            ] == list(teacher.transitions[0].observation)
            assert audit["initial_train_observation_exact"]
            assert result["observation_clock"] == asdict(recipe)
            assert result["clock_configuration_exact"] is True
            rows = len(episode["transitions"])
            assert 1 <= rows <= 50
            assert result["prediction_attempts"] == result["prediction_returns"] == rows
            assert result["validated_prediction_rows"] == rows
            assert result["clock_encoding_attempts"] == result["clock_encoding_returns"] == rows
            assert result["clock_encoded_values"] == 43 * rows
            assert result["clock_values"] == [
                step / 50 if recipe.elapsed else 0.0 for step in range(rows)
            ]
            assert result["optimizer_updates"] == 0
            audit["frozen_transform_calls"] = rows
            audit["frozen_transform_rows"] = rows
            audit["frozen_transform_feature_values"] = 43 * rows
            assert result["validated_prediction_bytes"] == 32 * rows
            assert result["work"]["completed_steps"] == rows
            assert result["work"]["step_attempts"] == rows
            assert result["work"]["completed_control_physics_steps"] == 5 * rows
            assert result["work"]["possible_failed_physics_steps"] == 0
            audit.update(
                complete=True,
                rows=rows,
                sparse_return=result["sparse_return"],
                any_success=result["any_success"],
                final_success=result["final_success"],
                optimizer_updates=result["optimizer_updates"],
                final_terminated=episode["transitions"][-1]["terminated"],
                final_truncated=episode["transitions"][-1]["truncated"],
            )
        except Exception as error:
            audit.update(
                complete=False,
                error=f"{type(error).__name__}: {error}",
                traceback=traceback.format_exc(),
            )
        finally:
            sys.argv = previous
            json.dump(audit, handle, indent=2, allow_nan=False)
            handle.write("\n")
    print(json.dumps(audit), flush=True)
    return 0 if audit["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
