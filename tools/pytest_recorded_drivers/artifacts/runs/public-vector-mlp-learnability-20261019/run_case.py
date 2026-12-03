"""One fixed public21 MLP A8/B8/A8 arm versus accepted RGB-MSE evidence."""

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import numpy as np

from scripts.run_native_stream_demo import (
    _project_public_inputs,
    _read_teacher,
    _unique_visual_fields,
)
from src.adapters.continuous_learnability_demo import run_continuous_learnability
from src.adapters.numpy_continuous_bc import ContinuousBCPolicy, _snapshot
from src.core.continuous_bc import OBJECTIVE
from src.core.observation_standardization import ObservationStandardization

stage = Path(__file__).resolve().parent
BASELINE_PATH = stage.parent / "visual-mlp-learnability-20261019" / "case.json"
WARM_PATH = stage.parent / "pick-cube-rgb-features-20261019" / "teacher-visual.json"
NEW_PATH = stage.parent / "visual-context-return-20261019" / "teacher-b.json"


def exact_json(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False
    )


def check_progress(sequence, warm, new):
    assert sequence["complete"] is True
    assert exact_json(
        sequence["settings"],
        dict(
            phase_updates=8,
            phases=["warm", "new", "warm_return"],
            max_training_updates=24,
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
            update_attempts=24,
            updates_completed=24,
            replay_examples_completed=0,
            next_tick=48,
        ),
    )
    assert exact_json(
        sequence["source_episodes"],
        {
            name: dict(episode_id=episode.episode_id, context=episode.context, role="train")
            for name, episode in (("warm", warm), ("new", new))
        },
    )
    assert exact_json([row["updates"] for row in sequence["checkpoints"]], [0, 8, 16, 24])
    expected_rows = [
        0,
        8 * len(warm.transitions),
        8 * (len(warm.transitions) + len(new.transitions)),
        8 * (2 * len(warm.transitions) + len(new.transitions)),
    ]
    assert exact_json([row["training_examples"] for row in sequence["checkpoints"]], expected_rows)
    assert len(sequence["applied_updates"]) == len(sequence["events"]) == 24
    for index, (receipt, event) in enumerate(
        zip(sequence["applied_updates"], sequence["events"], strict=True)
    ):
        episode = new if 8 <= index < 16 else warm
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
        assert receipt["diagnostic"]["definition"] == OBJECTIVE
        loss = receipt["diagnostic"]["value"]
        assert type(loss) in (int, float) and np.isfinite(loss)
        assert event["deferred_exact"] is event["success_validated"] is True
        assert exact_json(event["applied"], [receipt])
    for row in sequence["checkpoints"]:
        assert row["state_exact"] is row["owners_exact"] is True


def load_inputs(report):
    assert BASELINE_PATH.stat().st_size <= 256 * 1024
    accepted = json.loads(
        BASELINE_PATH.read_text(encoding="utf8"), object_pairs_hook=_unique_visual_fields
    )
    json.dumps(accepted, allow_nan=False)  # Reject nonfinite prior metrics before spending SGD.
    assert accepted["complete"] is True
    assert accepted["python"] == sys.version and accepted["numpy"] == np.__version__
    baseline = accepted["sequence"]
    warm = _read_teacher(WARM_PATH, 17, visual_observation=True)
    new = _read_teacher(NEW_PATH, 19, visual_observation=True)
    assert len(warm.transitions) == 29 and len(new.transitions) == 30
    check_progress(baseline, warm, new)
    for name, expected in dict(
        optimizer_updates=24,
        training_rows=704,
        unique_source_rows=59,
        repeated_training_rows=645,
        replay_budget_rows=0,
        conditioning_calls=8,
        conditioning_rows=236,
        residual_calls=8,
        residual_rows=236,
        actor_prediction_calls=8,
        actor_prediction_rows=236,
    ).items():
        assert type(baseline["work"][name]) is int and baseline["work"][name] == expected, name
    raw = baseline["policy"]["observation_standardization"]
    transform = ObservationStandardization(
        tuple(raw["means"]), tuple(raw["scales"]), raw["fitted_rows"]
    )
    assert transform.fitted_rows == 29 and len(transform.means) == 789
    assert exact_json(
        baseline["policy"],
        asdict(ContinuousBCPolicy(warm.spec, observation_standardization=transform)),
    )
    report["source_paths"] = dict(
        warm=str(WARM_PATH), new=str(NEW_PATH), baseline=str(BASELINE_PATH)
    )
    projected_warm, projected_new, work = _project_public_inputs(warm, new)
    report["input_projection"] = work
    report["baseline_new_optimizer_updates"] = 0
    return projected_warm, projected_new, baseline


def verify_pair(current, baseline, warm, new):
    check_progress(current, warm, new)
    for name in ("settings", "source_episodes", "progress"):
        assert exact_json(current[name], baseline[name]), name
    assert current["policy"]["spec"]["observation_dim"] == 21
    assert baseline["policy"]["spec"]["observation_dim"] == 789
    for name in (
        "hidden_dim",
        "seed",
        "learning_rate",
        "momentum",
        "training_role",
        "binary_gripper_axis",
    ):
        assert exact_json(current["policy"][name], baseline["policy"][name]), name
    assert current["expected_standardization_checked"] is False
    for name in ("action_units", "lower_bounds", "upper_bounds"):
        assert exact_json(current["policy"]["spec"][name], baseline["policy"]["spec"][name])
    for name in (
        "optimizer_updates",
        "training_rows",
        "unique_source_rows",
        "repeated_training_rows",
        "replay_budget_rows",
        "conditioning_calls",
        "conditioning_rows",
        "residual_calls",
        "residual_rows",
        "actor_prediction_calls",
        "actor_prediction_rows",
    ):
        assert type(current["work"][name]) is int
        assert current["work"][name] == baseline["work"][name], name
    assert current["work"]["optimizer_updates"] == 24
    for name in ("warm", "new"):
        assert (
            current["checkpoints"][0]["contexts"][name]["conditioning"]["conditioning"][
                "objective_definition"
            ]
            == OBJECTIVE
        )


def comparison(current, baseline):
    endpoints = []
    for now, old in zip(current["checkpoints"], baseline["checkpoints"], strict=True):
        row = dict(updates=now["updates"], contexts={})
        for name in ("warm", "new"):
            public = now["contexts"][name]["residual"]["residuals"]["overall"]
            rgb = old["contexts"][name]["residual"]["residuals"]["overall"]
            axes = []
            for actual, previous in zip(public["axes"], rgb["axes"], strict=True):
                assert actual["index"] == previous["index"] and actual["unit"] == previous["unit"]
                axes.append(
                    dict(
                        index=actual["index"],
                        unit=actual["unit"],
                        public21_minus_rgb={
                            key: actual[key] - previous[key]
                            for key in actual
                            if key not in ("index", "unit", "active")
                        },
                    )
                )
            row["contexts"][name] = dict(
                public21_half_mse=public["normalized_half_mse"],
                rgb_half_mse=rgb["normalized_half_mse"],
                public21_minus_rgb=public["normalized_half_mse"] - rgb["normalized_half_mse"],
                axes=axes,
            )
        endpoints.append(row)
    return dict(
        primary_endpoint=24,
        primary_direction="public21 minus RGB-MSE, negative better; A/B separately",
        primary={
            name: endpoints[-1]["contexts"][name]["public21_minus_rgb"] for name in ("warm", "new")
        },
        endpoints=endpoints,
        signed_metric_differences={
            name: current["metrics"][name] - baseline["metrics"][name]
            for name in baseline["metrics"]
        },
        initialization_comparison="different input dimension changes parameter shape and RNG draw layout; no initial parity",
    )


def save_state(candidate, report):
    state = candidate.snapshot_state()
    _snapshot(state, candidate.policy)
    assert exact_json(asdict(state.policy), report["sequence"]["policy"])
    expected_rows = report["sequence"]["checkpoints"][-1]["training_examples"]
    assert type(state.completed_updates) is int and state.completed_updates == 24
    assert type(state.training_examples) is int and state.training_examples == expected_rows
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
    with (stage / "final-state.npz").open("xb") as handle:
        np.savez(handle, **arrays)
    report["state_archive"].update(
        save_returns=1, file_bytes=(stage / "final-state.npz").stat().st_size
    )
    assert report["state_archive"]["file_bytes"] <= 128 * 1024


def run_case(report):
    warm, new, baseline = load_inputs(report)
    report["baseline"] = baseline
    report["sequence_attempted"] = True
    result = run_continuous_learnability(warm, new)
    # Preserve paid work before any comparison, state check or archive failure.
    report["sequence"] = result.report
    assert result.report["complete"] is True and result.candidate is not None
    verify_pair(result.report, baseline, warm, new)
    save_state(result.candidate, report)
    report["comparison"] = comparison(result.report, baseline)
    previous = baseline["policy"]["observation_standardization"]
    actual = result.report["policy"]["observation_standardization"]
    report["normalization_prefix_difference"] = {
        name: max(abs(a - b) for a, b in zip(actual[name], previous[name][:21], strict=True))
        for name in ("means", "scales")
    }
    report["complete"] = True


def main() -> int:
    output = stage / "case.json"
    if output.exists() or (stage / "final-state.npz").exists():
        raise FileExistsError("existing fixed public21 learnability evidence")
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
    assert len(payload.encode("utf8")) <= 512 * 1024
    with output.open("x", encoding="utf8") as handle:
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
