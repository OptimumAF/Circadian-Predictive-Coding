"""One fixed raw-versus-standardized TRAIN comparison; no simulator/evaluation."""

import argparse
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import resource
import time
import traceback

import numpy as np

from src.adapters.numpy_continuous_bc import (
    ContinuousBCPolicy,
    NumpyContinuousBCLearner,
    fit_training_standardization,
)
from src.core.continuous_bc import OBJECTIVE
from src.core.learner_ports import TrainingUpdateFailed

saved = importlib.import_module("artifacts.runs.continuous-bc-residuals-20261019.diagnose_saved")


def observe(model, episode, labels, record):
    before = model.snapshot_state()
    record["diagnosis_attempts"] += 1
    report = model.diagnose_training_episode(episode, labels)
    record["diagnosis_returns"] += 1
    item = dict(total_updates=before.completed_updates, diagnostic=asdict(report))
    record["checkpoints"].append(item)
    item["full_state_exact"] = saved.same_state(before, model.snapshot_state())
    assert item["full_state_exact"]
    assert (
        report.prediction_calls,
        report.prediction_rows,
        report.prediction_values,
        report.prediction_bytes,
    ) == (1, 29, 116, 928)
    objective = report.residuals.overall.normalized_half_mse
    weighted = sum(x.summary.rows * x.summary.normalized_half_mse for x in report.residuals.stages)
    assert abs(weighted / 29 - objective) <= 1e-12
    print(
        f"TRAIN method={record['method']} updates={before.completed_updates} loss={objective}",
        flush=True,
    )


def train(model, episode, labels, record, state_path):
    started = time.monotonic()
    try:
        observe(model, episode, labels, record)
        for total in range(1, 257):
            record["update_attempts"] += 1
            diagnostic = model.train_episode(episode)
            record["update_returns"] += 1
            record["published_updates"] += 1
            record["training_rows"] += 29
            record["updates"].append(dict(total_update=total, **asdict(diagnostic)))
            assert diagnostic.definition == OBJECTIVE
            if total in (64, 128, 256):
                observe(model, episode, labels, record)
        final = model.snapshot_state()
        assert final.completed_updates == 256 and final.training_examples == 7424
        record["final_updates"] = final.completed_updates
        record["final_training_rows"] = final.training_examples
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
        ) == (256, 256, 256, 7424, 4, 4)
        record["complete"] = True
    except Exception as error:
        record.update(complete=False, error=f"{type(error).__name__}: {error}")
        if isinstance(error, TrainingUpdateFailed):
            record["failed_native_work"] = error.work
        try:
            observed = model.snapshot_state()
            record["observed_updates_after_failure"] = observed.completed_updates
            record["observed_training_rows_after_failure"] = observed.training_examples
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


def method_record(label, model):
    return dict(
        method=label,
        complete=False,
        policy=asdict(model.policy),
        update_attempts=0,
        update_returns=0,
        published_updates=0,
        training_rows=0,
        diagnosis_attempts=0,
        diagnosis_returns=0,
        state_save_attempts=0,
        state_save_returns=0,
        updates=[],
        checkpoints=[],
        transform_call_upper_bound=0,
        transform_completed_call_lower_bound=0,
        transform_row_upper_bound=0,
        transform_completed_row_lower_bound=0,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf8") as handle:
        started = time.monotonic()
        result = dict(
            complete=False,
            fit_attempts=0,
            fit_returns=0,
            methods=[],
            simulator_calls=0,
            probe_file_reads=0,
            final_data_reads=0,
        )
        try:
            episode, labels = saved.load_training()
            fit_started = time.monotonic()
            result["fit_attempts"] = 1
            transform = fit_training_standardization(episode)
            result["fit_returns"] = 1
            result["fit_elapsed_seconds"] = time.monotonic() - fit_started
            result["fit_rows"], result["fit_values"] = 29, 1218
            result["transform_numeric_payload_bytes"] = 2 * 42 * 8
            raw = NumpyContinuousBCLearner(ContinuousBCPolicy(episode.spec))
            standardized = NumpyContinuousBCLearner(
                ContinuousBCPolicy(episode.spec, observation_standardization=transform)
            )
            a, b = raw.snapshot_state(), standardized.snapshot_state()
            result["initial_arrays_and_counters_exact"] = (
                a.completed_updates == b.completed_updates == 0
                and a.training_examples == b.training_examples == 0
                and all(
                    np.array_equal(x, y)
                    for x, y in zip(
                        (*a.parameters, *a.velocity), (*b.parameters, *b.velocity), strict=True
                    )
                )
            )
            assert result["initial_arrays_and_counters_exact"]
            for label, model in (("raw", raw), ("standardized", standardized)):
                record = method_record(label, model)
                result["methods"].append(record)
                train(
                    model, episode, labels, record, args.output.with_name(f"{label}-256-state.npz")
                )
            first, second = result["methods"]
            raw_loss = first["checkpoints"][-1]["diagnostic"]["residuals"]["overall"][
                "normalized_half_mse"
            ]
            assert abs(raw_loss - 0.03201160330924184) <= 1e-12
            result["comparison"] = [
                dict(
                    total_updates=a["total_updates"],
                    standardized_minus_raw=(
                        b["diagnostic"]["residuals"]["overall"]["normalized_half_mse"]
                        - a["diagnostic"]["residuals"]["overall"]["normalized_half_mse"]
                    ),
                )
                for a, b in zip(first["checkpoints"], second["checkpoints"], strict=True)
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
            assert len(encoded.encode("utf8")) <= 512 * 1024
            handle.write(encoded)
    print(json.dumps({k: v for k, v in result.items() if k != "methods"}))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
