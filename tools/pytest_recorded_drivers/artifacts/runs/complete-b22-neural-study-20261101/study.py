"""ONE cold complete220 fit and fixed known-TRAIN native qualification."""

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]
sys.path.insert(0, str(ROOT))
INPUTS = (
    ROOT / "artifacts/runs/push-memory-control-20261021/run.json",
    ROOT / "artifacts/runs/state-readiness-acquisition-20261020/teacher-19.json",
)
LIMITS = dict(
    source_opens=8,
    memory_opens=4,
    teacher_opens=4,
    inits=1,
    normal_calls=2,
    normal_values=1024,
    sgd=64,
    sgd_rows=14080,
    sgd_returns=64,
    forwards=320,
    forward_rows=16000,
    forward_returns=320,
    gradients=80,
    gradient_rows=14600,
    gradient_returns=80,
    diagnostic_predictions=14,
    diagnostic_prediction_rows=440,
    native_predictions=200,
    native_prediction_rows=200,
    prediction_returns=214,
    readouts=2,
    readout_returns=2,
    forks=2048,
    snapshots=65536,
    creations=4,
    creation_returns=4,
    controls=200,
    control_returns=200,
    closes=8,
    close_returns=8,
    forbidden=0,
)


class Meter:
    def __init__(self, started, memory, io_work):
        self.started, self.memory, self.io_work = started, memory, io_work
        self.counts = dict.fromkeys(LIMITS, 0)
        self.stopped, self.phase = None, "fit"

    def check(self):
        if self.stopped is None:
            if time.monotonic() - self.started >= 90:
                self.stopped = "90-second permanent workstop"
            elif self.memory.peak_bytes is None or self.memory.peak_bytes > 1792 * 1024**2:
                self.stopped = "RSS unavailable/exceeds1792MiB"
            elif self.io_work["bytes"] > 4 * 1024**2:
                self.stopped = "source IO exceeds4MiB"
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
                raise RuntimeError("cleanup count exceeded")
        else:
            meter.charge(key)
        if rows is not None:
            counter, index = rows
            meter.charge(counter, len(args[index]))
        result = original(*args, **kwargs)
        if returned is not None:
            meter.counts[returned] += 1
        return result

    setattr(owner, name, call)


def audit(meter, event, args):
    if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    if isinstance(args[1], str) and not any(c in args[1] for c in ("r", "+")):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    if path in INPUTS:
        meter.charge("source_opens")
        meter.charge("memory_opens" if path == INPUTS[0] else "teacher_opens")
    elif path.is_relative_to(ROOT / "artifacts") and not path.is_relative_to(STAGE):
        meter.charge("forbidden")


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def pins():
    values = json.loads((STAGE / "source-pins.json").read_text())
    for relative, expected in values.items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError("source changed: " + relative)
    return len(values)


def state_record(state):
    return dict(
        policy=asdict(state.policy),
        parameters=[a.tolist() for a in state.parameters],
        velocity=[a.tolist() for a in state.velocity],
        completed_updates=state.completed_updates,
        training_examples=state.training_examples,
    )


def birth(owner):
    state = owner._state
    return (state, owner._policy, owner._policy.spec, *state.parameters, *state.velocity)


def main():
    from src.shared.process_memory import ProcessRssSampler

    with (STAGE / "case.SPENT").open("x"):
        pass
    with (STAGE / "actual.json").open("x") as destination:
        started = time.monotonic()
        io_work = dict(attempts=0, returns=0, bytes=0)
        report = dict(
            complete=False, error=None, cases=[], source_reads=io_work, native_admitted=False
        )
        paid = []
        original_cases, case_seals = report["cases"], []
        with ProcessRssSampler(interval_seconds=0.02) as memory:
            meter = Meter(started, memory, io_work)
            sys.addaudithook(lambda event, args: audit(meter, event, args))
            try:
                import numpy as np
                from scripts import diagnose_pick19_memory as inputs
                from scripts import push_cube_correction_weights as weighting
                from scripts import push_cube_training_readouts as readouts
                from scripts.maniskill_continuous_smoke import run_frozen_rollout
                from scripts.push_cube_continuation_study import roll_push
                from src.adapters.numpy_continuous_bc import (
                    ContinuousBCPolicy,
                    NumpyContinuousBCLearner,
                )
                from src.adapters.numpy_continuous_pc import NumpyContinuousPCLearner
                from src.adapters.continuous_mixed_training import mixed_training_source
                from src.adapters.continuous_train_continuation import (
                    run_continuous_train_continuation,
                )
                from src.adapters.continuous_learnability_modes import same_continuous_state
                from src.core import continuous_bc as core
                from src.core.cube_taskspace_state import cube_taskspace_spec
                from src.core.pick_cube_taskspace_history import PickCubeTaskSpaceHistoryRecipe
                from src.infra.maniskill_continuous import ManiSkillPickCubeEpisode
                from src.infra.maniskill_push_cube import ManiSkillPushCubeEpisode

                if np.__version__ != "1.26.4" or Path.cwd().resolve() != ROOT:
                    raise RuntimeError("declared NumPy/cwd differs")
                report["environment"] = dict(
                    python=sys.version.split()[0], numpy=np.__version__, cwd=str(ROOT)
                )
                report["pins_before"] = pins()
                wrap(meter, NumpyContinuousBCLearner, "__init__", "inits")
                wrap(
                    meter,
                    NumpyContinuousBCLearner,
                    "train_batch",
                    "sgd",
                    rows=("sgd_rows", 1),
                    returned="sgd_returns",
                )
                wrap(meter, NumpyContinuousBCLearner, "train_head_gauss_newton_batch", "forbidden")
                wrap(meter, NumpyContinuousPCLearner, "__init__", "forbidden")
                wrap(meter, NumpyContinuousBCLearner, "fork", "forks")
                wrap(meter, NumpyContinuousBCLearner, "snapshot_state", "snapshots")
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
                    core,
                    "continuous_bc_loss_and_gradients",
                    "gradients",
                    rows=("gradient_rows", 0),
                    returned="gradient_returns",
                )
                wrap(
                    meter, readouts, "run_training_readout", "readouts", returned="readout_returns"
                )
                for kind in (ManiSkillPickCubeEpisode, ManiSkillPushCubeEpisode):
                    wrap(meter, kind, "__init__", "creations", returned="creation_returns")
                    wrap(meter, kind, "step", "controls", returned="control_returns")
                    wrap(meter, kind, "close", "closes", returned="close_returns", cleanup=True)
                original_predict = NumpyContinuousBCLearner.predict

                def predict(owner, features):
                    key = "native" if meter.phase == "native" else "diagnostic"
                    meter.charge(key + "_predictions")
                    meter.charge(key + "_prediction_rows", len(features))
                    result = original_predict(owner, features)
                    meter.counts["prediction_returns"] += 1
                    return result

                NumpyContinuousBCLearner.predict = predict

                b22, _, _, bank, _, receipt = inputs.read_pick19_inputs(work=io_work)
                by_name = dict(bank)
                old = tuple((name, by_name[name]) for name in weighting.AGGREGATED_GROUPS)
                groups = weighting.complete_b22_training_groups(old, b22)
                raw_weights, recipe = weighting.build_complete_b22_correction_weights(groups)
                array_weights = np.asarray(raw_weights, dtype=np.float64)
                group_seal = encoded([asdict(e) for _, e in groups])
                owners = tuple(
                    (item, item[1], item[1].spec, item[1].transitions, tuple(item[1].transitions))
                    for item in groups
                )
                recipe_seal, receipt_seal = encoded(recipe), encoded(receipt)
                report["inputs"] = [
                    dict(
                        group=n,
                        episode_id=e.episode_id,
                        context=e.context,
                        role=e.role,
                        rows=len(e.transitions),
                    )
                    for n, e in groups
                ]
                report["recipe"], report["sources"] = (
                    json.loads(recipe_seal),
                    json.loads(receipt_seal),
                )

                def seal(key):
                    paid.append((key, report[key], encoded(report[key])))

                def data_guard():
                    meter.check()
                    if (
                        encoded([asdict(e) for _, e in groups]) != group_seal
                        or encoded(recipe) != recipe_seal
                        or encoded(receipt) != receipt_seal
                        or tuple(array_weights) != raw_weights
                    ):
                        raise RuntimeError("original inputs/recipe/receipt/weights changed")
                    for item, ep, spec, transitions, rows in owners:
                        if (
                            item[1] is not ep
                            or ep.spec is not spec
                            or ep.transitions is not transitions
                            or any(a is not b for a, b in zip(ep.transitions, rows, strict=True))
                        ):
                            raise RuntimeError("original input binding replaced")
                    for key, original, value in paid:
                        if report.get(key) is not original or encoded(original) != value:
                            raise RuntimeError("preceding paid report changed: " + key)
                    if report.get("cases") is not original_cases or len(original_cases) != len(
                        case_seals
                    ):
                        raise RuntimeError("native paid-prefix holder replaced")
                    for actual, (original, result, value) in zip(
                        original_cases, case_seals, strict=True
                    ):
                        if (
                            actual is not original
                            or actual.get("result") is not result
                            or encoded(actual) != value
                        ):
                            raise RuntimeError("preceding native paid result changed")

                inputs._require_sources(receipt, io_work)
                data_guard()
                training_rng = random.getstate(), np.random.get_state()
                original_generator = np.random.default_rng

                class CountedGenerator:
                    def __init__(self, seed):
                        self.generator = original_generator(seed)

                    def standard_normal(self, shape):
                        meter.charge("normal_calls")
                        meter.charge("normal_values", int(np.prod(shape)))
                        return self.generator.standard_normal(shape)

                try:
                    np.random.default_rng = CountedGenerator
                    source = NumpyContinuousBCLearner(ContinuousBCPolicy(cube_taskspace_spec()))
                finally:
                    np.random.default_rng = original_generator
                initial = source.snapshot_state()
                source_birth = birth(source)
                initial_mixed = mixed_training_source(source)
                mixed_initial = initial_mixed.snapshot_state()
                mixed_birth = birth(initial_mixed)
                report["initial_state"] = state_record(mixed_initial)
                seal("initial_state")

                def guard():
                    data_guard()
                    for owner, identity, expected in (
                        (source, source_birth, initial),
                        (initial_mixed, mixed_birth, mixed_initial),
                    ):
                        if any(
                            a is not b for a, b in zip(birth(owner), identity, strict=True)
                        ) or not same_continuous_state(owner.snapshot_state(), expected):
                            raise RuntimeError("original cold source/initial mixed copy changed")

                report["before"] = readouts.run_training_readout(
                    initial_mixed,
                    groups,
                    label="cold220-before",
                    guard=guard,
                    corrective=True,
                    aggregated=True,
                    complete_b22=True,
                )
                seal("before")
                if not report["before"]["complete"]:
                    raise RuntimeError("before TRAIN readout incomplete")
                fitted = run_continuous_train_continuation(
                    source,
                    groups[0][1],
                    references=tuple(e for _, e in groups[1:]),
                    updates=64,
                    update_rule="bp_mixed",
                    row_weights=array_weights,
                    maximum_rows=220,
                )
                report["fit"] = fitted.report
                seal("fit")
                guard()
                if not fitted.report["complete"] or fitted.candidate is None:
                    raise RuntimeError("TRAIN fit incomplete")
                candidate = fitted.candidate
                final = candidate.snapshot_state()
                if (final.completed_updates, final.training_examples) != (64, 14080):
                    raise RuntimeError("declared64/14080 candidate missing")
                candidate_birth = birth(candidate)

                def all_guard():
                    guard()
                    if any(
                        a is not b for a, b in zip(birth(candidate), candidate_birth, strict=True)
                    ) or not same_continuous_state(final, candidate.snapshot_state()):
                        raise RuntimeError("fitted candidate changed")

                report["after"] = readouts.run_training_readout(
                    candidate,
                    groups,
                    label="cold220-after",
                    guard=all_guard,
                    corrective=True,
                    aggregated=True,
                    complete_b22=True,
                )
                seal("after")
                if not report["after"]["complete"]:
                    raise RuntimeError("after TRAIN readout incomplete")
                observed_rng = np.random.get_state()
                report["training_global_rng_unchanged"] = (
                    random.getstate() == training_rng[0]
                    and observed_rng[0] == training_rng[1][0]
                    and np.array_equal(observed_rng[1], training_rng[1][1])
                    and observed_rng[2:] == training_rng[1][2:]
                )
                if not report["training_global_rng_unchanged"]:
                    raise RuntimeError("training global RNG changed")
                inputs._require_sources(receipt, io_work)
                all_guard()
                memory.sample()
                report["fit_stage_seconds"], report["fit_stage_peak_bytes"] = (
                    time.monotonic() - started,
                    memory.peak_bytes,
                )
                if report["fit_stage_seconds"] > 60 or memory.peak_bytes > 512 * 1024**2:
                    raise RuntimeError("original fit-stage time/RSS gate failed")
                if (meter.counts["sgd"], meter.counts["sgd_returns"], meter.counts["sgd_rows"]) != (
                    64,
                    64,
                    14080,
                ):
                    raise RuntimeError("original fit charges differ")
                report["final_state"] = state_record(final)
                seal("final_state")
                report["pins_before_native"] = pins()
                if report["pins_before_native"] != report["pins_before"]:
                    raise RuntimeError("declared source pins differ before native admission")
                report["native_admitted"] = True
                meter.phase = "native"
                for task, seed in (("push", 17), ("pick", 17), ("pick", 19), ("pick", 20)):
                    all_guard()
                    result = (
                        roll_push(candidate, label="neural220-fixed17", seed=seed)
                        if task == "push"
                        else run_frozen_rollout(
                            STAGE / f"pick-{seed}.json",
                            learner=candidate,
                            train_seed=seed,
                            action_history_recipe=PickCubeTaskSpaceHistoryRecipe(),
                        ).report
                    )
                    case = dict(task=task, seed=seed, result=result)
                    report["cases"].append(case)
                    case_seals.append((case, result, encoded(case)))
                    if task == "pick" and (STAGE / f"pick-{seed}.json").stat().st_size > 1024**2:
                        raise RuntimeError("native Pick trace exceeds1MiB")
                    if not result["complete"] or result.get("optimizer_updates") != 0:
                        raise RuntimeError("native endpoint incomplete/updated")
                    if task == "push":
                        if result.get("source_unchanged") is not True:
                            raise RuntimeError("Push candidate changed")
                    elif any(
                        result.get(k) is not True
                        for k in (
                            "frozen_state_exact",
                            "original_owner_exact",
                            "action_history_exact",
                        )
                    ):
                        raise RuntimeError("Pick state/history proof incomplete")
                inputs._require_sources(receipt, io_work)
                all_guard()
                report["source_and_candidate_unchanged"] = True
                report["pins_after"] = pins()
                if any(
                    meter.counts[key] != 4
                    for key in ("creations", "creation_returns", "closes", "close_returns")
                ):
                    raise RuntimeError("four complete native lifecycle receipts required")
                report["complete"] = True
            except Exception as error:
                report["error"] = f"{type(error).__name__}: {error}"
            finally:
                memory.sample()
                report.update(
                    work=meter.counts,
                    permanent_stop=meter.stopped,
                    seconds=time.monotonic() - started,
                    peak_bytes=memory.peak_bytes,
                    unreturned_sgd_possible=meter.counts["sgd"] != meter.counts["sgd_returns"],
                    unreturned_control_possible=meter.counts["controls"]
                    != meter.counts["control_returns"],
                )
                report["budget_ok"] = (
                    report["seconds"] <= 105
                    and 0 < (memory.peak_bytes or 0) <= 2 * 1024**3
                    and meter.stopped is None
                )
                if not report["budget_ok"]:
                    report["complete"] = False
                payload = encoded(report)
                if len(payload.encode()) > 4 * 1024**2:
                    raise RuntimeError("report exceeds4MiB; incomplete/spent")
                destination.write(payload + "\n")
                print(
                    encoded(
                        {
                            k: report[k]
                            for k in (
                                "complete",
                                "error",
                                "work",
                                "source_reads",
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
