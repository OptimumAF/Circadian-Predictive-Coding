"""One frozen-map four-endpoint native qualification, not a training driver."""

import hashlib
import json
import os
from pathlib import Path
import sys
import time

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / "artifacts/runs/continuous-affine-feasibility-20261101/FITTED-MODEL.json"
DIGEST = "e07dd3c0e8783079afa5b4998c0ef7316ac00c2adba6c8a02b383088c24e0f4f"
LIMITS = dict(
    model_reads=1,
    readers=4,
    forks=3,
    snapshots=10000,
    predictions=200,
    prediction_rows=200,
    prediction_returns=200,
    creations=4,
    creation_returns=4,
    controls=200,
    control_returns=200,
    closes=8,
    close_returns=8,
    forbidden=0,
)


class Meter:
    def __init__(self, started, memory):
        self.started, self.memory = started, memory
        self.counts = dict.fromkeys(LIMITS, 0)
        self.stopped = None
        self.clips = [0, 0, 0, 0]

    def check(self):
        if self.stopped is None:
            if time.monotonic() - self.started >= 107:
                self.stopped = "107-second permanent workstop"
            elif self.memory.peak_bytes is None or self.memory.peak_bytes > 1792 * 1024**2:
                self.stopped = "RSS unavailable/exceeds1792MiB"
        if self.stopped is not None:
            raise RuntimeError(self.stopped)

    def charge(self, key, amount=1):
        self.check()
        self.counts[key] += amount
        if self.counts[key] > LIMITS[key]:
            self.stopped = f"permanent work cap: {key}"
            raise RuntimeError(self.stopped)


def wrap(meter, owner, name, attempt, returned=None, *, cleanup=False):
    original = getattr(owner, name)

    def call(*args, **kwargs):
        if cleanup:
            # Cleanup stays available after a permanent workstop; never renew it.
            meter.counts[attempt] += 1
            if meter.counts[attempt] > LIMITS[attempt]:
                raise RuntimeError("cleanup call cap exceeded")
        else:
            meter.charge(attempt)
        result = original(*args, **kwargs)
        if returned is not None:
            # Acknowledge observed native returns before any resource check so
            # the caller retains its cleanup owner, even at the time boundary.
            meter.counts[returned] += 1
        return result

    setattr(owner, name, call)


def audit_read(meter, event, args):
    if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    mode = args[1]
    if isinstance(mode, str) and not any(flag in mode for flag in ("r", "+")):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    if path == SOURCE:
        meter.charge("model_reads")
    elif path.is_relative_to(ROOT / "artifacts") and not path.is_relative_to(STAGE):
        meter.charge("forbidden")


def pins():
    manifest = json.loads((STAGE / "source-pins.json").read_text())
    for relative, digest in manifest.items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != digest:
            raise RuntimeError("source changed: " + relative)
    return len(manifest)


def load_reader():
    from src.adapters.readonly_continuous_affine import readonly_affine_from_fit_record
    from src.core.continuous_affine_fit import DEFINITION

    with SOURCE.open("rb") as source:
        raw = source.read(4096)
    if len(raw) != 2066 or hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("cached new fitted map differs from accepted export")
    record = json.loads(raw)
    if (
        record["definition"] != DEFINITION
        or record["source_actual_sha256"]
        != "4d42e4dafe86713cb81221bc9b6867e692e270e2de8e8ef7418e92b4ad90fa3a"
        or record["qualification"]
        != "accepted TRAIN fit only; physical/native/deployed use unqualified"
    ):
        raise ValueError("cached model provenance/qualification differs")
    return readonly_affine_from_fit_record(record["model"], role="train")


def main():
    from src.shared.process_memory import ProcessRssSampler

    with (STAGE / "case.SPENT").open("x"):
        pass
    with (STAGE / "actual.json").open("x") as destination:
        started = time.monotonic()
        report = dict(
            complete=False,
            error=None,
            cases=[],
            work=None,
            model_unchanged=None,
            attempt=2,
            prior_failed_attempt="continuous-affine-native-20261101",
            prior_model_reads=1,
            prior_body_seconds=2.959096991,
        )
        with ProcessRssSampler(interval_seconds=0.02) as memory:
            meter = Meter(started, memory)
            sys.addaudithook(lambda event, args: audit_read(meter, event, args))
            try:
                import numpy as np
                from src.adapters import readonly_continuous_affine as adapter
                from src.adapters.numpy_continuous_bc import NumpyContinuousBCLearner
                from src.adapters.numpy_continuous_pc import NumpyContinuousPCLearner
                from src.core import continuous_affine_fit as core
                from scripts.maniskill_continuous_smoke import run_frozen_rollout
                from scripts.push_cube_continuation_study import roll_push
                from src.infra.maniskill_continuous import ManiSkillPickCubeEpisode
                from src.infra.maniskill_push_cube import ManiSkillPushCubeEpisode
                from src.core.pick_cube_taskspace_history import PickCubeTaskSpaceHistoryRecipe

                if np.__version__ != "1.26.4" or Path.cwd().resolve() != ROOT:
                    raise RuntimeError("native environment/cwd differs")
                report["environment"] = dict(
                    python=sys.version.split()[0], numpy=np.__version__, cwd=str(ROOT)
                )
                report["source_pins_before"] = pins()
                wrap(meter, adapter.ReadonlyContinuousAffine, "__init__", "readers")
                wrap(meter, adapter.ReadonlyContinuousAffine, "fork", "forks")
                wrap(meter, adapter.ReadonlyContinuousAffine, "snapshot_state", "snapshots")
                for owner in (NumpyContinuousBCLearner, NumpyContinuousPCLearner):
                    for name in ("__init__", "train_batch", "restore_state"):
                        wrap(meter, owner, name, "forbidden")
                wrap(meter, core, "fit_continuous_affine", "forbidden")
                for owner in (ManiSkillPickCubeEpisode, ManiSkillPushCubeEpisode):
                    wrap(meter, owner, "__init__", "creations", "creation_returns")
                    wrap(meter, owner, "step", "controls", "control_returns")
                    wrap(meter, owner, "close", "closes", "close_returns", cleanup=True)
                original_predict = adapter.predict_continuous_affine

                def predict(model, features):
                    meter.charge("predictions")
                    meter.charge("prediction_rows", len(features))
                    if features.shape != (1, 12):
                        raise ValueError("one fixed TS12 prediction required")
                    result = original_predict(model, features)
                    meter.counts["prediction_returns"] += 1
                    meter.clips = [
                        a + b for a, b in zip(meter.clips, result.clipped_per_axis, strict=True)
                    ]
                    return result

                adapter.predict_continuous_affine = predict
                reader = load_reader()
                initial = reader.snapshot_state()
                report["source_model"] = dict(
                    sha256=DIGEST,
                    bytes=2066,
                    fit_rows=initial.model.fit_rows,
                    rank=initial.model.rank,
                    condition=initial.model.condition_number,
                )
                for label, seed in (("push", 17), ("pick", 17), ("pick", 19), ("pick", 20)):
                    meter.check()
                    if reader.snapshot_state() != initial:
                        raise RuntimeError("preceding endpoint changed original model")
                    if label == "push":
                        result = roll_push(reader, label="affine-fixed17", seed=seed)
                    else:
                        result = run_frozen_rollout(
                            STAGE / f"pick-{seed}.json",
                            learner=reader,
                            train_seed=seed,
                            action_history_recipe=PickCubeTaskSpaceHistoryRecipe(),
                        ).report
                    report["cases"].append(dict(task=label, seed=seed, result=result))
                    if label == "pick" and (STAGE / f"pick-{seed}.json").stat().st_size > 1024**2:
                        raise RuntimeError("Pick trace exceeds1MiB; retained/spent")
                    if not result["complete"]:
                        raise RuntimeError("incomplete endpoint: " + label + str(seed))
                    if (
                        result.get("policy") != "frozen_readonly_continuous_affine"
                        or result.get("optimizer_updates") != 0
                    ):
                        raise RuntimeError("endpoint policy/update definition differs")
                    if label == "push":
                        if result.get("source_unchanged") is not True:
                            raise RuntimeError("Push source changed")
                    elif any(
                        result.get(key) is not True
                        for key in (
                            "frozen_state_exact",
                            "original_owner_exact",
                            "action_history_exact",
                        )
                    ):
                        raise RuntimeError("Pick ownership/history unqualified")
                    if reader.snapshot_state() != initial:
                        raise RuntimeError("endpoint changed original model")
                report["model_unchanged"] = reader.snapshot_state() == initial
                report["source_pins_after"] = pins()
                if (
                    meter.counts["creations"] != 4
                    or meter.counts["creation_returns"] != 4
                    or meter.counts["closes"] != 4
                    or meter.counts["close_returns"] != 4
                ):
                    raise RuntimeError("four qualified native creations/closures required")
                meter.check()
                report["complete"] = True
            except Exception as error:
                report["error"] = f"{type(error).__name__}: {error}"
            finally:
                memory.sample()
                report.update(
                    work=meter.counts,
                    permanent_stop=meter.stopped,
                    clipped_coordinates=meter.clips,
                    seconds=time.monotonic() - started,
                    peak_bytes=memory.peak_bytes,
                    unreturned_prediction_possible=meter.counts["predictions"]
                    != meter.counts["prediction_returns"],
                    unreturned_control_possible=meter.counts["controls"]
                    != meter.counts["control_returns"],
                )
                report["cumulative_body_seconds"] = 2.959096991 + report["seconds"]
                report["cumulative_model_read_attempts"] = 1 + meter.counts["model_reads"]
                report["budget_ok"] = (
                    report["seconds"] <= 117
                    and report["cumulative_body_seconds"] <= 120
                    and report["cumulative_model_read_attempts"] <= 2
                    and 0 < (memory.peak_bytes or 0) <= 2 * 1024**3
                    and meter.stopped is None
                )
                if not report["budget_ok"]:
                    report["complete"] = False
                payload = json.dumps(report, allow_nan=False)
                if len(payload.encode()) > 4 * 1024**2:
                    raise RuntimeError("native report exceeds4MiB; output incomplete/spent")
                destination.write(payload + "\n")
                print(
                    json.dumps(
                        {
                            k: report[k]
                            for k in (
                                "complete",
                                "error",
                                "work",
                                "seconds",
                                "peak_bytes",
                                "budget_ok",
                            )
                        }
                    )
                )
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
