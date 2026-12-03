"""One frozen final256 TRAIN-context case through the existing smoke entry point."""

import argparse
from dataclasses import asdict
import faulthandler
import importlib
import json
from pathlib import Path
import sys
import traceback
from typing import cast

import numpy as np

from scripts import maniskill_continuous_smoke as smoke
from src.adapters.numpy_continuous_bc import (
    ContinuousBCPolicy,
    ContinuousBCSnapshot,
    NumpyContinuousBCLearner,
)
from src.core.continuous_bc import Parameters
from src.core.observation_standardization import ObservationStandardization

saved = importlib.import_module("artifacts.runs.continuous-bc-residuals-20261019.diagnose_saved")
stage = Path(__file__).resolve().parent
source = stage


def restore_final(episode):
    path = source / "train-comparison.json"
    assert path.stat().st_size <= 512 * 1024
    experiment = json.loads(path.read_text())
    assert (
        experiment["complete"] is True and experiment["initial_arrays_and_counters_exact"] is True
    )
    matches = [item for item in experiment["methods"] if item["method"] == "standardized"]
    assert len(matches) == 1
    metadata = matches[0]
    assert metadata["complete"] is True
    assert all(item["full_state_exact"] is True for item in metadata["checkpoints"])
    assert metadata["final_updates"] == 256 and metadata["final_training_rows"] == 7424
    assert metadata["state_file"] == "standardized-256-state.npz"
    value = metadata["policy"]["observation_standardization"]
    transform = ObservationStandardization(
        tuple(value["means"]), tuple(value["scales"]), value["fitted_rows"]
    )
    assert transform.fitted_rows == 29
    policy = ContinuousBCPolicy(episode.spec, observation_standardization=transform)
    declared_policy = dict(metadata["policy"])
    declared_policy.setdefault("binary_gripper_axis", None)
    assert declared_policy == json.loads(json.dumps(asdict(policy)))
    path = source / "standardized-256-state.npz"
    assert path.stat().st_size <= 1024**2
    with np.load(path, allow_pickle=False) as arrays:
        assert set(arrays.files) == {f"{prefix}{i}" for prefix in ("p", "v") for i in range(4)}
        parameters = cast(Parameters, tuple(arrays[f"p{i}"].copy() for i in range(4)))
        velocity = cast(Parameters, tuple(arrays[f"v{i}"].copy() for i in range(4)))
    model = NumpyContinuousBCLearner(policy)
    model.restore_state(ContinuousBCSnapshot(policy, parameters, velocity, 256, 7424))
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit_path = args.output.with_name("rollout-audit.json")
    with audit_path.open("x", encoding="utf8") as handle:
        audit = dict(complete=False, runtime_attempts=0, runtime_returns=0)
        previous = sys.argv
        try:
            faulthandler.enable()
            teacher, _ = saved.load_training()
            model = restore_final(teacher)
            before = model.snapshot_state()
            sys.argv = ["maniskill_continuous_smoke", "--output", str(args.output)]
            print("TRAIN standardized frozen256 rollout=attempt seed=17", flush=True)
            audit["runtime_attempts"] = 1
            code = smoke.main(learner=model)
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
            rows = len(episode["transitions"])
            assert 1 <= rows <= 50
            assert result["prediction_attempts"] == result["prediction_returns"] == rows
            assert result["validated_prediction_rows"] == rows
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
