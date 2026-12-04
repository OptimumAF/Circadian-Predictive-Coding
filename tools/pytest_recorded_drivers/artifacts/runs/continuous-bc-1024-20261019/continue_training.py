"""One fixed matched TRAIN continuation from accepted256 states to1024."""

import argparse
from dataclasses import asdict
import importlib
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
from src.core.continuous_bc import OBJECTIVE, Parameters
from src.core.learner_ports import TrainingUpdateFailed
from src.core.observation_standardization import ObservationStandardization

previous = importlib.import_module(
    "artifacts.runs.continuous-bc-standardization-20261019.comparison"
)
saved = previous.saved
source = Path(__file__).resolve().parent.parent / "continuous-bc-standardization-20261019"
STARTING_LOSSES = {"raw": 0.03201160330924184, "standardized": 0.01905001046969516}


def restore_owner(metadata, episode):
    label = metadata["method"]
    assert label in STARTING_LOSSES and metadata["complete"] is True
    assert metadata["final_updates"] == 256 and metadata["final_training_rows"] == 7424
    assert metadata["state_file"] == f"{label}-256-state.npz"
    value = metadata["policy"]["observation_standardization"]
    transform = None
    if label == "standardized":
        assert set(value) == {"means", "scales", "fitted_rows"}
        transform = ObservationStandardization(
            tuple(value["means"]), tuple(value["scales"]), value["fitted_rows"]
        )
        assert transform.fitted_rows == 29
    else:
        assert value is None
    policy = ContinuousBCPolicy(episode.spec, observation_standardization=transform)
    declared_policy = dict(metadata["policy"])
    declared_policy.setdefault("binary_gripper_axis", None)
    assert declared_policy == json.loads(json.dumps(asdict(policy)))
    path = source / metadata["state_file"]
    assert path.stat().st_size <= 1024**2
    with np.load(path, allow_pickle=False) as arrays:
        assert set(arrays.files) == {f"{prefix}{i}" for prefix in ("p", "v") for i in range(4)}
        parameters = cast(Parameters, tuple(arrays[f"p{i}"].copy() for i in range(4)))
        velocity = cast(Parameters, tuple(arrays[f"v{i}"].copy() for i in range(4)))
    owner = NumpyContinuousBCLearner(policy)
    owner.restore_state(ContinuousBCSnapshot(policy, parameters, velocity, 256, 7424))
    return owner


def continue_model(owner, episode, labels, record, state_path):
    original = owner.snapshot_state()
    model = owner.fork()
    started = time.monotonic()
    try:
        previous.observe(model, episode, labels, record)
        first = record["checkpoints"][0]["diagnostic"]["residuals"]["overall"][
            "normalized_half_mse"
        ]
        assert abs(first - STARTING_LOSSES[record["method"]]) <= 1e-12
        for total in range(257, 1025):
            record["update_attempts"] += 1
            diagnostic = model.train_episode(episode)
            record["update_returns"] += 1
            record["published_updates"] += 1
            record["training_rows"] += 29
            record["updates"].append(dict(total_update=total, **asdict(diagnostic)))
            assert diagnostic.definition == OBJECTIVE
            if total in (512, 1024):
                previous.observe(model, episode, labels, record)
        final = model.snapshot_state()
        record["source_owner_exact"] = saved.same_state(original, owner.snapshot_state())
        assert record["source_owner_exact"]
        assert final.completed_updates == 1024 and final.training_examples == 29696
        record["final_updates"], record["final_training_rows"] = 1024, 29696
        arrays = {f"p{i}": value for i, value in enumerate(final.parameters)}
        arrays.update({f"v{i}": value for i, value in enumerate(final.velocity)})
        record["state_save_attempts"] = 1
        with state_path.open("xb") as handle:
            np.savez(handle, **arrays)
        record["state_save_returns"] = 1
        record["state_file"] = state_path.name
        record["state_file_bytes"] = state_path.stat().st_size
        record["state_raw_bytes"] = sum(value.nbytes for value in arrays.values())
        assert record["state_raw_bytes"] == 48192 and record["state_file_bytes"] <= 1024**2
        assert (
            record["update_attempts"],
            record["update_returns"],
            record["published_updates"],
            record["training_rows"],
            record["diagnosis_attempts"],
            record["diagnosis_returns"],
        ) == (768, 768, 768, 22272, 3, 3)
        record["complete"] = True
    except Exception as error:
        record.update(complete=False, error=f"{type(error).__name__}: {error}")
        if isinstance(error, TrainingUpdateFailed):
            record["failed_native_work"] = error.work
        try:
            observed = model.snapshot_state()
            record["observed_updates_after_failure"] = observed.completed_updates
            record["observed_training_rows_after_failure"] = observed.training_examples
            record["source_owner_exact"] = saved.same_state(original, owner.snapshot_state())
        except Exception as observation_error:
            record["failure_state_observation"] = "UNKNOWN"
            record["failure_state_observation_error"] = str(observation_error)
        raise
    finally:
        record["elapsed_seconds"] = time.monotonic() - started
        if record["policy"]["observation_standardization"] is not None:
            record["transform_call_upper_bound"] = (
                record["update_attempts"] + record["diagnosis_attempts"]
            )
            record["transform_completed_call_lower_bound"] = (
                record["update_returns"] + record["diagnosis_returns"]
            )
            record["transform_row_upper_bound"] = 29 * record["transform_call_upper_bound"]
            record["transform_completed_row_lower_bound"] = (
                29 * record["transform_completed_call_lower_bound"]
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf8") as handle:
        started = time.monotonic()
        result = dict(
            complete=False,
            restoration_attempts=0,
            restoration_returns=0,
            methods=[],
            fit_calls=0,
            simulator_calls=0,
            probe_file_reads=0,
            final_data_reads=0,
            historical_updates=512,
            historical_training_rows=14848,
        )
        try:
            episode, labels = saved.load_training()
            path = source / "train-comparison.json"
            assert path.stat().st_size <= 512 * 1024
            prior = json.loads(path.read_text())
            assert prior["complete"] is True and prior["initial_arrays_and_counters_exact"] is True
            assert [m["method"] for m in prior["methods"]] == ["raw", "standardized"]
            owners = []
            for metadata in prior["methods"]:
                result["restoration_attempts"] += 1
                owner = restore_owner(metadata, episode)
                result["restoration_returns"] += 1
                owners.append((owner, owner.snapshot_state()))
                record = previous.method_record(metadata["method"], owner)
                result["methods"].append(record)
                continue_model(
                    owner,
                    episode,
                    labels,
                    record,
                    args.output.with_name(f"{metadata['method']}-1024-state.npz"),
                )
            result["all_source_owners_exact"] = all(
                saved.same_state(before, owner.snapshot_state()) for owner, before in owners
            )
            assert result["all_source_owners_exact"]
            raw, std = result["methods"]
            result["comparison"] = [
                dict(
                    total_updates=a["total_updates"],
                    standardized_minus_raw=(
                        b["diagnostic"]["residuals"]["overall"]["normalized_half_mse"]
                        - a["diagnostic"]["residuals"]["overall"]["normalized_half_mse"]
                    ),
                )
                for a, b in zip(raw["checkpoints"], std["checkpoints"], strict=True)
            ]
            for method in result["methods"]:
                base = STARTING_LOSSES[method["method"]]
                method["changes_from_256"] = [
                    dict(
                        total_updates=x["total_updates"],
                        change=x["diagnostic"]["residuals"]["overall"]["normalized_half_mse"]
                        - base,
                    )
                    for x in method["checkpoints"]
                ]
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
            assert len(encoded.encode("utf8")) <= 1024**2
            handle.write(encoded)
    print(json.dumps({k: v for k, v in result.items() if k != "methods"}))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
