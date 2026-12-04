"""ONE mixed-objective arm versus unchanged accepted visual MSE evidence."""

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import numpy as np

from scripts.run_native_stream_demo import _read_teacher
from src.adapters.continuous_learnability_demo import run_continuous_learnability
from src.adapters.numpy_continuous_bc import ContinuousBCPolicy, NumpyContinuousBCLearner
from src.core.observation_standardization import ObservationStandardization
from src.core.continuous_bc import MIXED_OBJECTIVE

stage = Path(__file__).resolve().parent


def exact_json(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(
        right, sort_keys=True, allow_nan=False
    )


def initial_parity(spec, statistics):
    mse = NumpyContinuousBCLearner(ContinuousBCPolicy(spec, observation_standardization=statistics))
    mixed = NumpyContinuousBCLearner(
        ContinuousBCPolicy(spec, observation_standardization=statistics, binary_gripper_axis=3)
    )
    left, right = mse.snapshot_state(), mixed.snapshot_state()
    flags = []
    for a, b in zip(
        left.parameters + left.velocity, right.parameters + right.velocity, strict=True
    ):
        flags.append(a.dtype == b.dtype == np.dtype("float64") and np.array_equal(a, b))
    assert all(flags) and len(flags) == 8
    assert (
        left.completed_updates
        == right.completed_updates
        == left.training_examples
        == right.training_examples
        == 0
    )
    assert exact_json(asdict(left.policy), dict(asdict(right.policy), binary_gripper_axis=None))
    return dict(
        template_initializations=2,
        template_optimizer_updates=0,
        all_eight_arrays_exact=flags,
        source_constructor="same unchanged deterministic class/seed/shape",
        array_values_per_template=sum(value.size for value in left.parameters + left.velocity),
        numeric_bytes_per_template=sum(value.nbytes for value in left.parameters + left.velocity),
    )


def verify_pair(mixed, mse):
    assert mixed["complete"] is mse["complete"] is True
    expected_policy = dict(mse["policy"], binary_gripper_axis=3)
    assert exact_json(mixed["policy"], expected_policy)
    assert mixed["expected_standardization_checked"] is True
    for name in ("settings", "source_episodes", "progress"):
        assert exact_json(mixed[name], mse[name]), name
    expected_work = dict(mse["work"], binary_gripper_loss_rows=940)
    assert exact_json(mixed["work"], expected_work)
    assert len(mixed["applied_updates"]) == len(mse["applied_updates"]) == 24
    for actual, previous in zip(mixed["applied_updates"], mse["applied_updates"], strict=True):
        assert actual["diagnostic"]["definition"] == MIXED_OBJECTIVE
        for name in previous:
            if name != "diagnostic":
                assert exact_json(actual[name], previous[name]), name
    assert [row["updates"] for row in mixed["checkpoints"]] == [0, 8, 16, 24]
    for actual, previous in zip(mixed["checkpoints"], mse["checkpoints"], strict=True):
        assert actual["state_exact"] is actual["owners_exact"] is True
        assert actual["training_examples"] == previous["training_examples"]
        for name in ("warm", "new"):
            context = actual["contexts"][name]
            original = previous["contexts"][name]
            assert context["episode_id"] == original["episode_id"]
            assert (
                context["conditioning"]["conditioning"]["objective_definition"] == MIXED_OBJECTIVE
            )
            actual_predictions = np.asarray(context["actor_predictions"], dtype=np.float64)
            old_predictions = np.asarray(original["actor_predictions"], dtype=np.float64)
            expected_shape = (
                original["residual"]["prediction_rows"],
                len(expected_policy["spec"]["action_units"]),
            )
            assert actual_predictions.shape == old_predictions.shape == expected_shape
            assert np.isfinite(actual_predictions).all() and np.isfinite(old_predictions).all()
            assert np.allclose(actual_predictions, old_predictions, rtol=0.0, atol=1e-12)
    for name in ("warm", "new"):
        a = mixed["checkpoints"][0]["contexts"][name]["residual"]
        b = mse["checkpoints"][0]["contexts"][name]["residual"]
        assert np.isclose(
            a["residuals"]["overall"]["normalized_half_mse"],
            b["residuals"]["overall"]["normalized_half_mse"],
            rtol=0.0,
            atol=1e-12,
        )


def comparison(mixed, mse):
    endpoints = []
    for current, previous in zip(mixed["checkpoints"], mse["checkpoints"], strict=True):
        row = dict(updates=current["updates"], contexts={})
        for name in ("warm", "new"):
            a = current["contexts"][name]["residual"]["residuals"]["overall"]
            b = previous["contexts"][name]["residual"]["residuals"]["overall"]
            axes = []
            for axis, old in zip(a["axes"], b["axes"], strict=True):
                assert axis["index"] == old["index"] and axis["unit"] == old["unit"]
                axes.append(
                    dict(
                        index=axis["index"],
                        unit=axis["unit"],
                        mixed_minus_mse={
                            key: axis[key] - old[key]
                            for key in axis
                            if key not in ("index", "unit", "active")
                        },
                    )
                )
            row["contexts"][name] = dict(
                mixed_half_mse=a["normalized_half_mse"],
                mse_half_mse=b["normalized_half_mse"],
                mixed_minus_mse=a["normalized_half_mse"] - b["normalized_half_mse"],
                axes=axes,
            )
        endpoints.append(row)
    return dict(
        primary_endpoint=24,
        primary_direction="mixed minus MSE, negative better; A/B separately",
        primary={
            name: endpoints[-1]["contexts"][name]["mixed_minus_mse"] for name in ("warm", "new")
        },
        endpoints=endpoints,
        signed_metric_differences={
            name: mixed["metrics"][name] - mse["metrics"][name] for name in mse["metrics"]
        },
        training_loss_comparison="unlike definitions; all raw losses retained, not ranked",
    )


def main() -> int:
    output = stage / "case.json"
    if output.exists():
        raise FileExistsError("existing fixed visual objective comparison")
    report: dict[str, Any] = dict(
        complete=False,
        python=sys.version,
        numpy=np.__version__,
        mse_new_optimizer_updates=0,
        guard_reads=0,
        probe_reads=0,
        final_reads=0,
        simulator_calls=0,
    )
    started = time.monotonic()
    try:
        baseline_path = stage.parent / "visual-mlp-learnability-20261019" / "case.json"
        assert baseline_path.stat().st_size <= 256 * 1024
        accepted = json.loads(baseline_path.read_text(encoding="utf8"))
        assert (
            accepted["complete"] is True
            and accepted["numpy"] == np.__version__
            and accepted["python"] == sys.version
        )
        baseline = accepted["sequence"]
        assert baseline["complete"] is True and baseline["policy"]["binary_gripper_axis"] is None
        report["mse_source"] = str(baseline_path)
        report["mse"] = baseline
        raw = baseline["policy"]["observation_standardization"]
        statistics = ObservationStandardization(
            tuple(raw["means"]), tuple(raw["scales"]), raw["fitted_rows"]
        )
        warm = _read_teacher(
            stage.parent / "pick-cube-rgb-features-20261019" / "teacher-visual.json",
            17,
            visual_observation=True,
        )
        new = _read_teacher(
            stage.parent / "visual-context-return-20261019" / "teacher-b.json",
            19,
            visual_observation=True,
        )
        assert (
            len(warm.transitions) == 29
            and len(new.transitions) == 30
            and warm.spec == new.spec
            and warm.spec.observation_dim == 789
        )
        report["initialization_parity"] = initial_parity(warm.spec, statistics)
        report["mixed_sequence_attempted"] = True
        result = run_continuous_learnability(
            warm, new, expected_standardization=statistics, binary_gripper_axis=3
        )
        report["mixed"] = result.report
        assert result.report["complete"] is True and result.candidate is not None
        assert exact_json(asdict(result.candidate.policy), result.report["policy"])
        verify_pair(result.report, baseline)
        report["comparison"] = comparison(result.report, baseline)
        report["complete"] = True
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
