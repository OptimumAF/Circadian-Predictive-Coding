"""Finish three fixed TRAIN observations; never initialize or train a learner."""

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

STAGE = Path(__file__).resolve().parent
PRIOR = STAGE.parent
ROOT = PRIOR.parents[2]
sys.path.insert(0, str(ROOT))
EXPORT = PRIOR / "FITTED-STATE.json"
EXPORT_HASH = "1d1df3dcf0d608a97aed745ca89165abd4c860f734886dba801adaaadd4a6b43"
ACTUAL_HASH = "9ae55c0d6aaf23481ba65acc39e2608773c0e696d5b7149a21d042d16363cc58"
SOURCES = (
    (
        ROOT / "artifacts/runs/push-memory-control-20261021/run.json",
        595227,
        "0ee63292661295619d485b074d7d617619c136ae026bcdb4294712c8f34e5dae",
    ),
    (
        ROOT / "artifacts/runs/state-readiness-acquisition-20261020/teacher-19.json",
        66627,
        "36addcef50a41a7ad1acf92d401645d89b2cdb8f53a88fba7cb421d89c9edc4a",
    ),
)
LIMITS = dict(
    restorations=1,
    state_opens=1,
    memory_opens=2,
    teacher_opens=2,
    forwards=150,
    forward_rows=150,
    forward_returns=150,
    predictions=150,
    prediction_rows=150,
    prediction_returns=150,
    creations=3,
    creation_returns=3,
    controls=150,
    control_returns=150,
    closes=6,
    close_returns=6,
    snapshots=65536,
    forks=16,
    forbidden=0,
)


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def state_record(state):
    return dict(
        policy=asdict(state.policy),
        parameters=[a.tolist() for a in state.parameters],
        velocity=[a.tolist() for a in state.velocity],
        completed_updates=state.completed_updates,
        training_examples=state.training_examples,
    )


def restore(record, bc, np, spec):
    """Exact declared full state through the existing validator; no RNG or fit."""
    if type(record) is not dict or set(record) != {
        "policy",
        "parameters",
        "velocity",
        "completed_updates",
        "training_examples",
    }:
        raise ValueError("full exact fitted state required")
    policy = bc.ContinuousBCPolicy(spec, binary_gripper_axis=3)
    if encoded(record["policy"]) != encoded(asdict(policy)):
        raise ValueError("declared fitted policy differs")
    for key, expected in (("completed_updates", 64), ("training_examples", 14080)):
        if type(record[key]) is not int or record[key] != expected:
            raise ValueError("permanently paid fitted counters differ")
    arrays = []
    for key in ("parameters", "velocity"):
        if type(record[key]) is not list or len(record[key]) != 4:
            raise ValueError("all four parameter/momentum arrays required")
        arrays.append(tuple(np.asarray(v, dtype=np.float64) for v in record[key]))
    state = bc._snapshot(bc.ContinuousBCSnapshot(policy, *arrays, 64, 14080), policy)
    if encoded(state_record(state)) != encoded(record):
        raise ValueError("full restored state differs from original record")
    owner = object.__new__(bc.NumpyContinuousBCLearner)
    owner._policy, owner._state = policy, state
    return owner


def birth(owner):
    state = owner._state
    return (state, owner._policy, owner._policy.spec, *state.parameters, *state.velocity)


def require_paid(cases, original_cases, seals):
    if cases is not original_cases or len(cases) != len(seals):
        raise RuntimeError("preceding paid holder replaced")
    for current, (original, result, value) in zip(cases, seals, strict=True):
        if (
            current is not original
            or current.get("result") is not result
            or encoded(current) != value
        ):
            raise RuntimeError("preceding paid native evidence changed")


def require_pick(result, seed):
    if type(result) is not dict or result.get("complete") is not True:
        raise RuntimeError("Pick endpoint incomplete")
    if type(result.get("optimizer_updates")) is not int or result["optimizer_updates"] != 0:
        raise RuntimeError("Pick optimizer contract differs")
    if result.get("seed") != seed or result.get("role") != "train":
        raise RuntimeError("fixed TRAIN reset differs")
    if any(
        result.get(k) is not True
        for k in ("frozen_state_exact", "original_owner_exact", "action_history_exact")
    ):
        raise RuntimeError("Pick state/owner/history proof incomplete")
    if result.get("prediction_attempts") != result.get("prediction_returns"):
        raise RuntimeError("unreturned Pick prediction possible")


class Meter:
    def __init__(self, started, memory):
        self.started, self.memory = started, memory
        self.counts = dict.fromkeys(LIMITS, 0)
        self.bytes, self.stopped = 0, None

    def check(self):
        if self.stopped is None:
            if time.monotonic() - self.started >= 45:
                self.stopped = "45-second permanent workstop"
            elif not self.memory.peak_bytes or self.memory.peak_bytes > 1792 * 1024**2:
                self.stopped = "RSS unavailable/exceeds1792MiB"
            elif self.bytes > 1378169:
                self.stopped = "new source/export IO cap exceeded"
        if self.stopped is not None:
            raise RuntimeError(self.stopped)

    def charge(self, key, amount=1):
        self.check()
        self.counts[key] += amount
        if self.counts[key] > LIMITS[key]:
            self.stopped = "permanent cap: " + key
            raise RuntimeError(self.stopped)


def wrap(meter, owner, name, key, *, rows=None, returned=None, cleanup=False):
    original = getattr(owner, name)

    def call(*args, **kwargs):
        if cleanup:
            meter.counts[key] += 1
            if meter.counts[key] > LIMITS[key]:
                raise RuntimeError("cleanup cap exceeded")
        else:
            meter.charge(key)
        if rows is not None:
            meter.charge(rows[0], len(args[rows[1]]))
        value = original(*args, **kwargs)
        if returned is not None:
            meter.counts[returned] += 1
        return value

    setattr(owner, name, call)


def audit(meter, event, args):
    if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    if isinstance(args[1], str) and not any(c in args[1] for c in ("r", "+")):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    if path == EXPORT:
        meter.charge("state_opens")
    elif path in (SOURCES[0][0], SOURCES[1][0]):
        meter.charge("memory_opens" if path == SOURCES[0][0] else "teacher_opens")
    elif path.is_relative_to(ROOT / "artifacts"):
        old_code = (PRIOR / "study.py", PRIOR / "PROTOCOL.md", PRIOR / "run-study.ps1")
        if path not in old_code and (
            not path.is_relative_to(STAGE)
            or path.suffix == ".json"
            and path.name != "source-pins.json"
        ):
            meter.charge("forbidden")


def read_bound(path, count, digest, meter):
    with path.open("rb") as handle:
        raw = handle.read(count + 1)
    meter.bytes += len(raw)
    meter.check()
    if len(raw) != count or hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError("bound source/export bytes differ: " + path.name)
    return raw


def main():
    from src.shared.process_memory import ProcessRssSampler

    with (STAGE / "case.SPENT").open("x"):
        pass
    with (STAGE / "actual.json").open("x") as destination:
        started = time.monotonic()
        report: dict[str, Any] = dict(complete=False, error=None, cases=[], native_admitted=False)
        original_cases = report["cases"]
        seals: list[tuple[dict[str, Any], dict[str, Any], str]] = []
        with ProcessRssSampler(interval_seconds=0.02) as memory:
            meter = Meter(started, memory)
            sys.addaudithook(lambda event, args: audit(meter, event, args))
            try:
                import numpy as np
                from src.adapters import numpy_continuous_bc as bc
                from src.adapters.numpy_continuous_pc import NumpyContinuousPCLearner
                from src.core import continuous_bc as core
                from src.core.cube_taskspace_state import cube_taskspace_spec
                from src.core.pick_cube_taskspace_history import PickCubeTaskSpaceHistoryRecipe
                from src.infra.maniskill_continuous import ManiSkillPickCubeEpisode
                from scripts.maniskill_continuous_smoke import run_frozen_rollout

                if np.__version__ != "1.26.4" or Path.cwd().resolve() != ROOT:
                    raise RuntimeError("declared NumPy/cwd differs")
                pin_values = json.loads((STAGE / "source-pins.json").read_text())
                expected_pins = tuple(pin_values.items())

                def pins():
                    meter.check()
                    for relative, digest in expected_pins:
                        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != digest:
                            raise RuntimeError("source changed: " + relative)
                    return len(expected_pins)

                report["pins_before"] = pins()
                for name in (
                    "__init__",
                    "train_batch",
                    "train_head_gauss_newton_batch",
                    "restore_state",
                ):
                    wrap(meter, bc.NumpyContinuousBCLearner, name, "forbidden")
                wrap(meter, NumpyContinuousPCLearner, "__init__", "forbidden")
                wrap(meter, core, "continuous_bc_loss_and_gradients", "forbidden")
                wrap(meter, bc.NumpyContinuousBCLearner, "fork", "forks")
                wrap(meter, bc.NumpyContinuousBCLearner, "snapshot_state", "snapshots")
                wrap(
                    meter,
                    core,
                    "_forward",
                    "forwards",
                    rows=("forward_rows", 0),
                    returned="forward_returns",
                )
                wrap(
                    meter,
                    bc.NumpyContinuousBCLearner,
                    "predict",
                    "predictions",
                    rows=("prediction_rows", 1),
                    returned="prediction_returns",
                )
                wrap(
                    meter,
                    ManiSkillPickCubeEpisode,
                    "__init__",
                    "creations",
                    returned="creation_returns",
                )
                wrap(
                    meter, ManiSkillPickCubeEpisode, "step", "controls", returned="control_returns"
                )
                wrap(
                    meter,
                    ManiSkillPickCubeEpisode,
                    "close",
                    "closes",
                    returned="close_returns",
                    cleanup=True,
                )

                for path, size, digest in SOURCES:
                    read_bound(path, size, digest, meter)
                raw = read_bound(EXPORT, 54461, EXPORT_HASH, meter)
                value = json.loads(raw)
                if value.get("source_actual_sha256") != ACTUAL_HASH:
                    raise RuntimeError("fitted export origin differs")
                state_value = value["final_state"]
                state_seal = encoded(state_value)
                meter.charge("restorations")
                candidate = restore(state_value, bc, np, cube_taskspace_spec())
                identity = birth(candidate)

                def guard():
                    meter.check()
                    require_paid(report.get("cases"), original_cases, seals)
                    if any(a is not b for a, b in zip(birth(candidate), identity, strict=True)):
                        raise RuntimeError("original restored state owner/arrays replaced")
                    if encoded(state_record(candidate.snapshot_state())) != state_seal:
                        raise RuntimeError("full restored state changed")
                    if encoded(state_value) != state_seal:
                        raise RuntimeError("original fitted record changed")

                guard()
                report["restored_counters"] = dict(completed_updates=64, training_examples=14080)
                report["export_sha256"], report["origin_sha256"] = EXPORT_HASH, ACTUAL_HASH
                report["pins_before_native"] = pins()
                report["native_admitted"] = True
                for seed in (17, 19, 20):
                    guard()
                    result = run_frozen_rollout(
                        STAGE / f"pick-{seed}.json",
                        learner=candidate,
                        train_seed=seed,
                        action_history_recipe=PickCubeTaskSpaceHistoryRecipe(),
                    ).report
                    case = dict(task="pick", seed=seed, result=result)
                    report["cases"].append(case)
                    seals.append((case, result, encoded(case)))
                    require_pick(result, seed)
                    guard()
                    if (STAGE / f"pick-{seed}.json").stat().st_size > 1024**2:
                        raise RuntimeError("Pick trace exceeds1MiB")
                for path, size, digest in SOURCES:
                    read_bound(path, size, digest, meter)
                guard()
                report["pins_after"] = pins()
                report["restored_owner_unchanged"] = True
                if any(
                    meter.counts[k] != 3
                    for k in ("creations", "creation_returns", "closes", "close_returns")
                ):
                    raise RuntimeError("three complete native lifetimes required")
                report["complete"] = True
            except Exception as error:
                report["error"] = f"{type(error).__name__}: {error}"
            finally:
                memory.sample()
                report.update(
                    work=meter.counts,
                    source_and_export_bytes=meter.bytes,
                    permanent_stop=meter.stopped,
                    seconds=time.monotonic() - started,
                    peak_bytes=memory.peak_bytes,
                )
                report["unreturned_control_possible"] = (
                    meter.counts["controls"] != meter.counts["control_returns"]
                )
                report["unreturned_prediction_possible"] = (
                    meter.counts["predictions"] != meter.counts["prediction_returns"]
                )
                report["budget_ok"] = (
                    report["seconds"] <= 55
                    and 0 < (memory.peak_bytes or 0) <= 2 * 1024**3
                    and meter.stopped is None
                )
                if not report["budget_ok"]:
                    report["complete"] = False
                payload = encoded(report)
                if len(payload.encode()) > 2 * 1024**2:
                    raise RuntimeError("new report exceeds2MiB; failed/spent")
                destination.write(payload + "\n")
                print(
                    encoded(
                        {
                            k: report[k]
                            for k in (
                                "complete",
                                "error",
                                "work",
                                "source_and_export_bytes",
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
