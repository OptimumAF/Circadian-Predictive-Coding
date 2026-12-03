"""One fixed TRAIN-only diagnostic; no simulator, probe file or update call."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import resource
import time
import traceback
from typing import cast

import numpy as np

from src.adapters.numpy_continuous_bc import (
    ContinuousBCPolicy,
    ContinuousBCSnapshot,
    NumpyContinuousBCLearner,
)
from src.core.continuous_bc import Parameters
from src.core.continuous_demonstration import (
    ContinuousActionSpec,
    ContinuousEpisode,
    ContinuousTransition,
)

stage = Path(__file__).resolve().parent
source = stage.parent / "pick-cube-task-teacher-20261019"


def load_training():
    path = source / "teacher-smoke.json"
    assert path.stat().st_size <= 8 * 1024**2
    raw = json.loads(path.read_text())
    assert raw["qualified"] is True and raw["final_success"] is True and raw["error"] is None
    assert raw["task"] == "PickCube-v1" and raw["controller"] == "pd_ee_delta_pos"
    assert raw["seed"] == 17 and raw["role"] == "train"
    value = raw["candidate_episode"]
    s = value["spec"]
    spec = ContinuousActionSpec(
        s["observation_dim"],
        tuple(s["action_units"]),
        tuple(s["lower_bounds"]),
        tuple(s["upper_bounds"]),
    )
    records = tuple(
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
    )
    episode = ContinuousEpisode(value["episode_id"], value["context"], value["role"], spec, records)
    assert episode.episode_id == "pick-cube-task-teacher-17" and episode.context == "pick-cube"
    assert episode.role == "train" and len(records) == 29 and records[-1].reward == 1
    assert spec.observation_dim == 42
    assert spec.action_units == (
        "normalized_root_dx",
        "normalized_root_dy",
        "normalized_root_dz",
        "normalized_gripper",
    )
    assert spec.lower_bounds == (-1.0,) * 4 and spec.upper_bounds == (1.0,) * 4
    labels = tuple(raw["stages"])
    assert labels == ("align",) * 8 + ("descend",) * 8 + ("grasp",) * 6 + ("lift",) * 7
    return episode, labels


def restored_learner(spec):
    policy = ContinuousBCPolicy(spec)
    model = NumpyContinuousBCLearner(policy)
    path = source / "bc-trained-state.npz"
    assert path.stat().st_size <= 1024**2
    with np.load(path, allow_pickle=False) as arrays:
        assert set(arrays.files) == {f"{prefix}{i}" for prefix in ("p", "v") for i in range(4)}
        parameters = cast(Parameters, tuple(arrays[f"p{i}"].copy() for i in range(4)))
        velocity = cast(Parameters, tuple(arrays[f"v{i}"].copy() for i in range(4)))
    # Accepted frozen pilot metadata; no probe-containing result file is read.
    model.restore_state(ContinuousBCSnapshot(policy, parameters, velocity, 64, 1856))
    return model


def same_state(before, after):
    return (
        before.policy == after.policy
        and before.completed_updates == after.completed_updates
        and before.training_examples == after.training_examples
        and all(
            np.array_equal(a, b)
            for a, b in zip(
                (*before.parameters, *before.velocity),
                (*after.parameters, *after.velocity),
                strict=True,
            )
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf8") as output:
        started = time.monotonic()
        result = dict(
            complete=False,
            diagnosis_attempts=0,
            diagnosis_returns=0,
            new_optimizer_updates=0,
            simulator_calls=0,
            probe_file_reads=0,
            prediction_call_upper_bound=1,
            prediction_row_upper_bound=29,
        )
        try:
            episode, labels = load_training()
            model = restored_learner(episode.spec)
            before = model.snapshot_state()
            print("diagnosis=TRAIN state=attempt rows=29", flush=True)
            result["diagnosis_attempts"] = 1
            diagnostic = model.diagnose_training_episode(episode, labels)
            result["diagnosis_returns"] = 1
            result["diagnostic"] = asdict(diagnostic)
            result["model_state_exact"] = same_state(before, model.snapshot_state())
            result["source_updates"] = before.completed_updates
            result["source_training_rows"] = before.training_examples
            assert result["model_state_exact"]
            report = diagnostic.residuals
            assert abs(report.overall.normalized_half_mse - 0.06227321620643583) <= 1e-12
            weighted = (
                sum(x.summary.rows * x.summary.normalized_half_mse for x in report.stages) / 29
            )
            assert abs(weighted - report.overall.normalized_half_mse) <= 1e-12
            assert diagnostic.prediction_calls == 1 and diagnostic.prediction_rows == 29
            assert diagnostic.prediction_values == 116 and diagnostic.prediction_bytes == 928
            result["complete"] = True
        except Exception as error:
            result.update(
                complete=False,
                error=f"{type(error).__name__}: {error}",
                traceback=traceback.format_exc(),
            )
        finally:
            result["elapsed_seconds"] = time.monotonic() - started
            result["linux_final_self_peak_rss_bytes"] = (
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            )
            encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
            assert len(encoded.encode("utf8")) <= 128 * 1024
            output.write(encoded)
    print(json.dumps({k: v for k, v in result.items() if k != "diagnostic"}))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
