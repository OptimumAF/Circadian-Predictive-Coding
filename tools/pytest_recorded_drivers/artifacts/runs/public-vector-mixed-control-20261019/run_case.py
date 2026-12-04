"""One fixed public21 mixed-objective arm against accepted p32 MSE evidence."""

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

from src.adapters.continuous_learnability_demo import _work, run_continuous_learnability
from src.adapters.numpy_continuous_bc import ContinuousBCPolicy, _snapshot
from src.core.continuous_bc import MIXED_OBJECTIVE, OBJECTIVE
from src.core.observation_standardization import ObservationStandardization

depth = importlib.import_module("artifacts.runs.public-vector-mlp-depth-20261019.run_case")
binary = importlib.import_module("artifacts.runs.visual-mlp-binary-control-20261019.run_case")
exact_json = depth.exact_json
initial_parity = binary.initial_parity
PHASE_UPDATES = 32
METRIC_DIRECTIONS = dict(depth.METRIC_DIRECTIONS)
stage = Path(__file__).resolve().parent
BASELINE_PATH = stage.parent / "public-vector-mlp-depth-20261019" / "case.json"


def policy_from(sequence, spec, binaryaxis):
    raw = sequence["policy"]["observation_standardization"]
    statistics = ObservationStandardization(
        tuple(raw["means"]), tuple(raw["scales"]), raw["fitted_rows"]
    )
    assert len(statistics.means) == 21
    policy = ContinuousBCPolicy(
        spec, observation_standardization=statistics, binary_gripper_axis=binaryaxis
    )
    assert exact_json(sequence["policy"], asdict(policy))
    return policy


def check_progress(sequence, warm, new, objective):
    """Bind mixed receipts explicitly; leave the accepted MSE validator unchanged."""
    assert objective in (OBJECTIVE, MIXED_OBJECTIVE)
    if objective == OBJECTIVE:
        depth.check_progress(sequence, warm, new, PHASE_UPDATES)
        return
    p, total = PHASE_UPDATES, 3 * PHASE_UPDATES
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
    assert exact_json([point["updates"] for point in sequence["checkpoints"]], [0, p, 2 * p, total])
    a, b = len(warm.transitions), len(new.transitions)
    assert exact_json(
        [point["training_examples"] for point in sequence["checkpoints"]],
        [0, p * a, p * (a + b), p * (2 * a + b)],
    )
    assert len(sequence["applied_updates"]) == len(sequence["events"]) == total
    rows = 0
    for index, (receipt, event) in enumerate(
        zip(sequence["applied_updates"], sequence["events"], strict=True)
    ):
        episode = new if p <= index < 2 * p else warm
        rows += len(episode.transitions)
        assert exact_json(
            receipt,
            dict(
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
            ),
        )
        loss = receipt["diagnostic"]["value"]
        assert receipt["diagnostic"]["definition"] == MIXED_OBJECTIVE
        assert type(loss) in (int, float) and math.isfinite(loss) and loss >= 0
        assert exact_json(
            event,
            dict(
                index=index,
                phase="warm" if index < p else "new" if index < 2 * p else "warm_return",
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
    assert all(
        point["state_exact"] is point["owners_exact"] is True for point in sequence["checkpoints"]
    )


def load_inputs(report):
    warm, new, p8, statistics = depth.load_inputs(report)
    accepted = depth.read_case(BASELINE_PATH)
    assert accepted["complete"] is True
    assert accepted["python"] == sys.version and accepted["numpy"] == np.__version__
    assert exact_json(accepted["input_projection"], report["input_projection"])
    mse = accepted["sequence"]
    depth.verify_pair(mse, p8, warm, new)
    assert exact_json(mse["policy"]["observation_standardization"], asdict(statistics))
    report["source_paths"]["mse_p32"] = str(BASELINE_PATH)
    report["mse_source"] = str(BASELINE_PATH)
    return warm, new, mse, statistics


def verify_pair(mixed, mse, warm, new):
    check_progress(mse, warm, new, OBJECTIVE)
    check_progress(mixed, warm, new, MIXED_OBJECTIVE)
    policy = policy_from(mixed, warm.spec, 3)
    mse_policy = policy_from(mse, warm.spec, None)
    assert exact_json(asdict(policy), dict(asdict(mse_policy), binary_gripper_axis=3))
    assert mixed["expected_standardization_checked"] is True
    episodes = dict(warm=warm, new=new)
    assert exact_json(mse["work"], _work(episodes, mse_policy, PHASE_UPDATES))
    assert exact_json(mixed["work"], _work(episodes, policy, PHASE_UPDATES))
    for name in ("settings", "source_episodes", "progress"):
        assert exact_json(mixed[name], mse[name]), name
    depth.validate_measurements(mse, warm, new)
    depth.validate_measurements(mixed, warm, new)
    for index, (now, before) in enumerate(
        zip(mixed["checkpoints"], mse["checkpoints"], strict=True)
    ):
        for name in ("warm", "new"):
            actual, previous = now["contexts"][name], before["contexts"][name]
            assert actual["episode_id"] == previous["episode_id"]
            conditioning = actual["conditioning"]["conditioning"]
            assert conditioning["objective_definition"] == MIXED_OBJECTIVE
            loss = conditioning["objective_loss"]
            assert type(loss) in (int, float) and math.isfinite(loss) and loss >= 0
            prediction_rows = previous["residual"]["prediction_rows"]
            a, b = (
                np.asarray(actual["actor_predictions"]),
                np.asarray(previous["actor_predictions"]),
            )
            assert a.shape == b.shape == (prediction_rows, 4)
            assert np.isfinite(a).all() and np.isfinite(b).all()
            assert np.allclose(a, b, rtol=0.0, atol=1e-12)
            if index == 0:
                left = actual["residual"]["residuals"]["overall"]
                right = previous["residual"]["residuals"]["overall"]
                pairs = [(left["normalized_half_mse"], right["normalized_half_mse"])]
                for axis, original in zip(left["axes"], right["axes"], strict=True):
                    pairs.extend(
                        (axis[key], original[key])
                        for key in axis
                        if key not in ("index", "unit", "active")
                    )
                assert all(math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12) for a, b in pairs)


def comparison(mixed, mse):
    # Why: reuse the existing all-axis comparison; its historical endpoint tag
    # is24, so bind this derived comparison to the prospectively fixed96 endpoint.
    result = binary.comparison(mixed, mse)
    result["primary_endpoint"] = 3 * PHASE_UPDATES
    result["metric_directions"] = dict(METRIC_DIRECTIONS)
    result["work_differences"] = {
        name: value - mse["work"].get(name, 0)
        for name, value in mixed["work"].items()
        if type(value) in (int, float)
    }
    result["exposure_comparison"] = (
        f"matched{mixed['work']['optimizer_updates']}updates/{mixed['work']['training_rows']}rows; "
        "dense MACs equal, CE elementwise work additional"
    )
    return result


def save_state(candidate, report):
    """Use the existing typed snapshot and finite eight-array NPZ convention."""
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
    warm, new, baseline, statistics = load_inputs(report)
    report["mse"] = baseline
    report["initialization_parity_attempted"] = True
    report["initialization_parity"] = initial_parity(warm.spec, statistics)
    report["sequence_attempted"] = True
    result = run_continuous_learnability(
        warm,
        new,
        expected_standardization=statistics,
        binary_gripper_axis=3,
        phase_updates=PHASE_UPDATES,
    )
    report["sequence"] = result.report  # Retain permanently paid work before checks.
    assert result.report["complete"] is True and result.candidate is not None
    verify_pair(result.report, baseline, warm, new)
    save_state(result.candidate, report)
    report["comparison"] = comparison(result.report, baseline)
    report["complete"] = True


def main():
    output = stage / "case.json"
    if output.exists() or (stage / "final-state.npz").exists():
        raise FileExistsError("existing fixed public21 mixed-control evidence")
    report: dict[str, Any] = dict(
        complete=False,
        python=sys.version,
        numpy=np.__version__,
        mse_new_optimizer_updates=0,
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
