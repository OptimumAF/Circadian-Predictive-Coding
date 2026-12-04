"""One fixed public21 A32/B32/A32 study; all comparison evidence is retained."""

from dataclasses import asdict
import importlib
import json
import math
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import numpy as np

from scripts.run_native_stream_demo import _unique_visual_fields
from src.adapters.continuous_learnability_demo import (
    _metrics,
    _work,
    run_continuous_learnability,
    validate_phase_updates,
)
from src.adapters.numpy_continuous_bc import ContinuousBCPolicy, _snapshot
from src.core.continuous_bc import OBJECTIVE
from src.core.observation_standardization import ObservationStandardization

old = importlib.import_module("artifacts.runs.public-vector-mlp-learnability-20261019.run_case")
stage = Path(__file__).resolve().parent
BASELINE_PATH = stage.parent / "public-vector-mlp-learnability-20261019" / "case.json"
PHASE_UPDATES = 32
METRIC_DIRECTIONS = dict(
    warm_acquisition_gain="positive better",
    new_acquisition_gain="positive better",
    warm_retention_loss="negative better",
    warm_return_recovery="positive better",
    warm_return_deficit="negative better",
    new_retention_loss="negative better",
)
exact_json = old.exact_json


def read_case(path):
    with path.open("rb") as handle:
        payload = handle.read(512 * 1024 + 1)
    assert len(payload) <= 512 * 1024, "baseline exceeds512KiB"
    value = json.loads(payload, object_pairs_hook=_unique_visual_fields)
    json.dumps(value, allow_nan=False)
    return value


def check_progress(sequence, warm, new, phase_updates):
    p = validate_phase_updates(phase_updates)
    total = 3 * p
    assert sequence["complete"] is True
    assert exact_json(
        sequence["settings"],
        dict(
            phase_updates=p,
            phases=["warm", "new", "warm_return"],
            max_training_updates=total,
            promotion_calls=0,
            simulator_calls=0,
            probe_reads=0,
            final_reads=0,
            guard_reads=0,
        ),
    )
    assert exact_json(
        sequence["progress"],
        dict(
            update_attempts=total,
            updates_completed=total,
            replay_examples_completed=0,
            next_tick=6 * p,
        ),
    )
    assert exact_json(
        sequence["source_episodes"],
        {
            name: dict(episode_id=episode.episode_id, context=episode.context, role="train")
            for name, episode in (("warm", warm), ("new", new))
        },
    )
    assert len(sequence["checkpoints"]) == 4
    assert exact_json([row["updates"] for row in sequence["checkpoints"]], [0, p, 2 * p, total])
    a, b = len(warm.transitions), len(new.transitions)
    assert exact_json(
        [row["training_examples"] for row in sequence["checkpoints"]],
        [0, p * a, p * (a + b), p * (2 * a + b)],
    )
    assert len(sequence["applied_updates"]) == len(sequence["events"]) == total
    rows = 0
    for index, (receipt, event) in enumerate(
        zip(sequence["applied_updates"], sequence["events"], strict=True)
    ):
        episode = new if p <= index < 2 * p else warm
        phase = "warm" if index < p else "new" if index < 2 * p else "warm_return"
        rows += len(episode.transitions)
        expected = dict(
            sample_id=f"mlp-batch-{index}",
            episode_id=episode.episode_id,
            event_id=f"mlp-label-{index}",
            actor_version="actor-0",
            learner_version="candidate-0",
            observed_at=2 * index,
            arrived_at=2 * index + 1,
            applied_at=2 * index + 1,
            update_number=index + 1,
            diagnostic=receipt["diagnostic"],
        )
        assert exact_json(receipt, expected)
        loss = receipt["diagnostic"]["value"]
        assert receipt["diagnostic"]["definition"] == OBJECTIVE
        assert type(loss) in (int, float) and math.isfinite(loss) and loss >= 0
        assert exact_json(
            event,
            dict(
                index=index,
                phase=phase,
                context="new" if episode is new else "warm",
                observed_at=2 * index,
                arrived_at=2 * index + 1,
                deferred_exact=True,
                update_attempted=True,
                applied=[receipt],
                success_validated=True,
                candidate_updates=index + 1,
                candidate_training_examples=rows,
            ),
        )
    assert all(row["state_exact"] is row["owners_exact"] is True for row in sequence["checkpoints"])


def policy_from(sequence, spec):
    raw = sequence["policy"]["observation_standardization"]
    stats = ObservationStandardization(
        tuple(raw["means"]), tuple(raw["scales"]), raw["fitted_rows"]
    )
    assert len(stats.means) == 21
    policy = ContinuousBCPolicy(spec, observation_standardization=stats)
    assert exact_json(sequence["policy"], asdict(policy))
    return policy


def validate_measurements(sequence, warm, new):
    for checkpoint in sequence["checkpoints"]:
        for name, episode in (("warm", warm), ("new", new)):
            overall = checkpoint["contexts"][name]["residual"]["residuals"]["overall"]
            assert type(overall["rows"]) is int and overall["rows"] == len(episode.transitions)
            assert type(overall["active_axes"]) is int and overall["active_axes"] == 4
            assert len(overall["axes"]) == 4
            values = [overall["normalized_half_mse"]]
            for index, axis in enumerate(overall["axes"]):
                assert type(axis["index"]) is int and axis["index"] == index
                assert axis["unit"] == episode.spec.action_units[index] and axis["active"] is True
                values.extend(
                    axis[field]
                    for field in (
                        "normalized_bias",
                        "normalized_mae",
                        "normalized_rmse",
                        "normalized_half_mse",
                        "maximum_absolute_normalized_error",
                    )
                )
            assert all(type(value) in (int, float) and math.isfinite(value) for value in values)
            assert overall["normalized_half_mse"] >= 0
            assert all(
                axis[field] >= 0
                for axis in overall["axes"]
                for field in (
                    "normalized_mae",
                    "normalized_rmse",
                    "normalized_half_mse",
                    "maximum_absolute_normalized_error",
                )
            )
    assert sequence["metrics"].keys() == METRIC_DIRECTIONS.keys()
    assert all(
        type(value) in (int, float) and math.isfinite(value)
        for value in sequence["metrics"].values()
    )
    assert exact_json(sequence["metrics"], _metrics(sequence["checkpoints"]))


def load_inputs(report):
    # Reuse the accepted qualified source/projection/RGB reference admission.
    warm, new, rgb = old.load_inputs(report)
    accepted = read_case(BASELINE_PATH)
    assert accepted["complete"] is True
    assert accepted["python"] == sys.version and accepted["numpy"] == np.__version__
    assert exact_json(accepted["input_projection"], report["input_projection"])
    baseline = accepted["sequence"]
    old.verify_pair(baseline, rgb, warm, new)
    check_progress(baseline, warm, new, 8)
    policy = policy_from(baseline, warm.spec)
    assert policy.observation_standardization.fitted_rows == len(warm.transitions)
    assert exact_json(baseline["work"], _work(dict(warm=warm, new=new), policy, 8))
    validate_measurements(baseline, warm, new)
    report["source_paths"].update(
        rgb_reference=report["source_paths"]["baseline"], baseline=str(BASELINE_PATH)
    )
    return warm, new, baseline, policy.observation_standardization


def verify_pair(current, baseline, warm, new):
    check_progress(current, warm, new, PHASE_UPDATES)
    old.check_progress(baseline, warm, new)
    policy = policy_from(current, warm.spec)
    assert exact_json(current["policy"], baseline["policy"])
    assert current["expected_standardization_checked"] is True
    assert exact_json(current["checkpoints"][0], baseline["checkpoints"][0])
    assert exact_json(current["work"], _work(dict(warm=warm, new=new), policy, PHASE_UPDATES))
    validate_measurements(current, warm, new)
    assert current["metrics"].keys() == baseline["metrics"].keys() == METRIC_DIRECTIONS.keys()


def comparison(current, baseline):
    endpoints = []
    for phase, now, previous in zip(
        ("initial", "warm", "new", "warm_return"),
        current["checkpoints"],
        baseline["checkpoints"],
        strict=True,
    ):
        row = dict(
            phase=phase, updates=now["updates"], baseline_updates=previous["updates"], contexts={}
        )
        for name in ("warm", "new"):
            actual = now["contexts"][name]["residual"]["residuals"]["overall"]
            before = previous["contexts"][name]["residual"]["residuals"]["overall"]
            axes = []
            for left, right in zip(actual["axes"], before["axes"], strict=True):
                assert exact_json(
                    [left[key] for key in ("index", "unit", "active")],
                    [right[key] for key in ("index", "unit", "active")],
                )
                axes.append(
                    dict(
                        index=left["index"],
                        unit=left["unit"],
                        p32_minus_p8={
                            key: left[key] - right[key]
                            for key in left
                            if key not in ("index", "unit", "active")
                        },
                    )
                )
            row["contexts"][name] = dict(
                p32_half_mse=actual["normalized_half_mse"],
                p8_half_mse=before["normalized_half_mse"],
                p32_minus_p8=actual["normalized_half_mse"] - before["normalized_half_mse"],
                axes=axes,
            )
        endpoints.append(row)
    return dict(
        primary_endpoint=96,
        primary_direction="p32 minus p8 final half-MSE; negative better; A/B separately",
        primary={name: endpoints[-1]["contexts"][name]["p32_minus_p8"] for name in ("warm", "new")},
        endpoints=endpoints,
        signed_metric_differences={
            name: current["metrics"][name] - baseline["metrics"][name] for name in METRIC_DIRECTIONS
        },
        metric_directions=dict(METRIC_DIRECTIONS),
        work_differences={
            name: value - baseline["work"][name]
            for name, value in current["work"].items()
            if type(value) in (int, float)
        },
        exposure_comparison="fourfold training rows/updates; unequal compute; corresponding phases, not equal update endpoints",
    )


def save_state(candidate, report):
    state = _snapshot(candidate.snapshot_state(), candidate.policy)
    assert exact_json(asdict(state.policy), report["sequence"]["policy"])
    assert type(state.completed_updates) is int and state.completed_updates == 96
    assert (
        type(state.training_examples) is int
        and state.training_examples == report["sequence"]["checkpoints"][-1]["training_examples"]
    )
    arrays = {
        f"{group}_{index}": value
        for group in ("parameters", "velocity")
        for index, value in enumerate(getattr(state, group))
    }
    report["state_archive"] = dict(
        updates=state.completed_updates,
        training_examples=state.training_examples,
        array_names=list(arrays),
        numeric_bytes=sum(value.nbytes for value in arrays.values()),
        save_attempts=1,
        save_returns=0,
    )
    assert report["state_archive"]["numeric_bytes"] == 26688
    with (stage / "final-state.npz").open("xb") as handle:
        np.savez(handle, **arrays)
    report["state_archive"].update(
        save_returns=1, file_bytes=(stage / "final-state.npz").stat().st_size
    )
    assert report["state_archive"]["file_bytes"] <= 128 * 1024


def run_case(report):
    warm, new, baseline, stats = load_inputs(report)
    report["baseline"] = baseline
    report["sequence_attempted"] = True
    result = run_continuous_learnability(
        warm, new, expected_standardization=stats, phase_updates=PHASE_UPDATES
    )
    # Why: comparison/archive failures must not hide returned permanently paid work.
    report["sequence"] = result.report
    assert result.report["complete"] is True and result.candidate is not None
    verify_pair(result.report, baseline, warm, new)
    save_state(result.candidate, report)
    report["comparison"] = comparison(result.report, baseline)
    report["complete"] = True


def main():
    output = stage / "case.json"
    if output.exists() or (stage / "final-state.npz").exists():
        raise FileExistsError("existing fixed p32 depth evidence")
    report: dict[str, Any] = dict(
        complete=False,
        python=sys.version,
        numpy=np.__version__,
        baseline_new_optimizer_updates=0,
        simulator_calls=0,
        guard_reads=0,
        probe_reads=0,
        final_reads=0,
        promotion_calls=0,
    )
    started = time.monotonic()
    try:
        run_case(report)
    except Exception as error:
        report.update(
            complete=False,
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
    report["elapsed_seconds"] = time.monotonic() - started
    payload = json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
    assert len(payload.encode("utf-8")) <= 512 * 1024
    with output.open("x", encoding="utf-8") as handle:
        handle.write(payload)
    print(
        json.dumps(
            dict(
                complete=report["complete"],
                elapsed_seconds=report["elapsed_seconds"],
                primary=report.get("comparison", {}).get("primary"),
                error=report.get("error"),
            )
        )
    )
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
