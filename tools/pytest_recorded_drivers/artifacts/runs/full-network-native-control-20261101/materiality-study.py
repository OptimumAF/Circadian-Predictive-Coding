"""One fixed all-parameter TRAIN fit; reuse existing native rollout components."""

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time
from typing import Any

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]
sys.path.insert(0, str(ROOT))
BUNDLE = ROOT / "examples/taskspace_memory/episodes.json"
EXPORT = ROOT / "artifacts/runs/complete-b22-neural-study-20261101/FITTED-STATE.json"
RESTORE = ROOT / "artifacts/runs/complete-b22-neural-study-20261101/pick-continuation/run.py"
INPUTS = (
    (BUNDLE, 166439, "f8086cca0919d3bee24ccd166c10c0153b103c9b40c34594c117d8c76bbaeb6b", 3),
    (EXPORT, 54461, "1d1df3dcf0d608a97aed745ca89165abd4c860f734886dba801adaaadd4a6b43", 2),
)
ORIGIN = "9ae55c0d6aaf23481ba65acc39e2608773c0e696d5b7149a21d042d16363cc58"
LIMITS = dict(
    forwards=255,
    forward_returns=255,
    forward_rows=10980,
    gradients=39,
    gradient_returns=39,
    gradient_rows=7260,
    solves=16,
    solve_returns=16,
    updates=16,
    update_returns=16,
    update_rows=3520,
    forks=8,
    fork_returns=8,
    snapshots=65536,
    snapshot_returns=65536,
    validators=65536,
    validator_returns=65536,
    known_state_copy_bytes=512 * 1024**2,
    reads=8,
    read_returns=8,
    read_bytes=995578,
    creations=4,
    creation_returns=4,
    controls=200,
    control_returns=200,
    closes=8,
    close_returns=8,
    consistency=6,
    consistency_returns=6,
    commands=7,
    command_returns=7,
    forbidden=0,
)
PRIOR_WORK = dict(
    reads=3,
    read_returns=3,
    read_bytes=387339,
    consistency=6,
    consistency_returns=6,
    forks=1,
    fork_returns=1,
    snapshots=3,
    snapshot_returns=3,
    validators=20,
    validator_returns=20,
    known_state_copy_bytes=401856,
)
CONSISTENCY_SOURCE = "b9332e62d6373b2bfcb0a2fd8190faf7205ea4163cedfb58662f89b6e40a8f32"
CONSISTENCY_EVIDENCE = dict(
    source_sha256=CONSISTENCY_SOURCE,
    source_complete=False,
    selected_pairs=4587,
    duplicate_input_pairs=1,
    raw_conflicts=1,
    native_conflicts=0,
)


def require_native_consistency(evidence):
    """Admit approximate fitting, retaining the accepted nonzero raw discrepancy."""
    if type(evidence) is not dict or set(evidence) != set(CONSISTENCY_EVIDENCE):
        raise ValueError("exact accepted consistency scalar fields required")
    if evidence["source_sha256"] != CONSISTENCY_SOURCE or evidence["source_complete"] is not False:
        raise ValueError("accepted prior incomplete observation differs")
    keys = ("selected_pairs", "duplicate_input_pairs", "raw_conflicts", "native_conflicts")
    if any(type(evidence[k]) is not int for k in keys) or not (
        evidence["selected_pairs"] == 4587
        and 0
        <= evidence["native_conflicts"]
        <= evidence["raw_conflicts"]
        <= evidence["duplicate_input_pairs"]
        <= evidence["selected_pairs"]
    ):
        raise ValueError("consistency coverage or native counters differ")
    if evidence["native_conflicts"]:
        raise ValueError("duplicate inputs demand conflicting native commands")
    if evidence != CONSISTENCY_EVIDENCE:
        raise ValueError("accepted paid consistency observations changed")


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def admitted_artifact_read(path):
    # The host is a declared pinned SOURCE, not an experiment data exception.
    return path in (
        STAGE / "run-materiality.ps1",
        STAGE / "materiality-pins.json",
    ) or path.suffix in (".py", ".pyc", ".md")


def require_prefix(records, original, seals):
    if records is not original or len(records) != len(seals):
        raise RuntimeError("paid prefix holder or length changed")
    for item, (native, seal) in zip(records, seals, strict=True):
        if item is not native or encoded(item) != seal:
            raise RuntimeError("preceding paid evidence changed")


def seal_record(records, seals, record):
    records.append(record)  # Retain returned evidence before its validation.
    seals.append((record, encoded(record)))


def paid_return(invoke, acknowledge, check, *, defer_check=False):
    value = invoke()
    acknowledge(value)  # Keep returned work before a later budget refusal.
    if not defer_check:
        check()
    return value


def restored_prefix(seals):
    """Preserve known returned evidence after refusing corruption; never resume."""
    return [json.loads(seal) for _, seal in seals]


def require_native(result, task, seed):
    if type(result) is not dict or result.get("complete") is not True:
        raise RuntimeError("native endpoint incomplete")
    if (
        type(result.get("seed")) is not int
        or result["seed"] != seed
        or result.get("role") != "train"
    ):
        raise RuntimeError("native TRAIN reset differs")
    if (
        any(
            type(result.get(k)) is not int or not 1 <= result[k] <= 50
            for k in ("prediction_attempts", "prediction_returns")
        )
        or result["prediction_attempts"] != result["prediction_returns"]
    ):
        raise RuntimeError("native prediction return missing")
    if task == "push":
        # The existing neural Push contract has no optimizer_updates field.
        if (
            result.get("source_unchanged") is not True
            or result.get("unreturned_native_work_unknown") is not False
            or result.get("unreturned_prediction_possible") is not False
        ):
            raise RuntimeError("Push frozen/native proof incomplete")
        if (
            any(
                type(result.get(k)) is not int or not 1 <= result[k] <= 50
                for k in ("control_attempts", "control_returns")
            )
            or result["control_attempts"] != result["control_returns"]
        ):
            raise RuntimeError("Push control return missing")
    elif task == "pick":
        if type(result.get("optimizer_updates")) is not int or result["optimizer_updates"] != 0:
            raise RuntimeError("Pick optimizer work differs")
        if any(
            result.get(key) is not True
            for key in ("frozen_state_exact", "original_owner_exact", "action_history_exact")
        ):
            raise RuntimeError("Pick frozen owner/history proof incomplete")
    else:
        raise ValueError("undeclared task")


def require_update(receipt, index):
    if type(receipt) is not dict or set(receipt) != {
        "index",
        "before",
        "after",
        "step_norm",
        "work",
        "completed_updates",
        "training_examples",
    }:
        raise RuntimeError("full update receipt shape differs")
    if (
        type(receipt["index"]) is not int
        or receipt["index"] != index
        or type(receipt["completed_updates"]) is not int
        or receipt["completed_updates"] != 64 + index
        or type(receipt["training_examples"]) is not int
        or receipt["training_examples"] != 14080 + 220 * index
        or type(receipt["before"]) is not float
        or type(receipt["after"]) is not float
        or not 0 <= receipt["after"] < receipt["before"]
        or type(receipt["step_norm"]) is not float
        or not 0 <= receipt["step_norm"] <= 1
    ):
        raise RuntimeError("strict update/counter evidence differs")
    work = receipt["work"]
    if (
        type(work) is not dict
        or any(
            type(work.get(key)) is not int or work[key] != value
            for key, value in (
                ("published_updates", 1),
                ("gradient_requests", 2),
                ("gradient_returns", 2),
                ("solve_attempts", 1),
                ("solve_returns", 1),
                ("accepted_proposals", 1),
            )
        )
        or work.get("unknown_partial_work") is not False
    ):
        raise RuntimeError("returned numerical paid work differs")
    encoded(receipt)  # Finite native JSON, no NaN/Inf acceptance.


def ordinary_rejection(error):
    work = error.work
    return (
        str(error)
        in (
            "full-network update rejected: no_strict_improvement",
            "full-network update rejected: zero_gradient",
            "full-network update rejected: no_active_axes",
        )
        and type(work) is dict
        and type(work.get("published_updates")) is int
        and work["published_updates"] == 0
        and work.get("unknown_partial_work") is False
        and type(work.get("accepted_proposals")) is int
        and work["accepted_proposals"] == 0
        and all(
            type(work.get(a)) is int and type(work.get(b)) is int and work[a] == work[b]
            for a, b in (
                ("gradient_requests", "gradient_returns"),
                ("solve_attempts", "solve_returns"),
            )
        )
    )


class Meter:
    def __init__(self, started, memory):
        self.started, self.memory = started, memory
        self.counts = dict.fromkeys(LIMITS, 0)
        self.counts.update(PRIOR_WORK)
        self.stopped = None

    def check(self):
        if self.stopped is None:
            if time.monotonic() - self.started >= 125:
                self.stopped = "125s permanent workstop"
            elif not self.memory.peak_bytes or self.memory.peak_bytes > 1792 * 1024**2:
                self.stopped = "RSS unavailable/exceeds1792MiB"
            elif any(
                type(self.counts[k]) is not int or not 0 <= self.counts[k] <= cap
                for k, cap in LIMITS.items()
            ):
                self.stopped = "permanent work cap/counter corruption"
        if self.stopped:
            raise RuntimeError(self.stopped)

    def charge(self, key, amount=1):
        self.check()
        self.counts[key] += amount
        self.check()


def read_bound(path, size, digest):
    with path.open("rb") as source:
        raw = source.read(size + 1)
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("bound input bytes differ: " + path.name)
    return raw


def main():
    from src.shared.process_memory import ProcessRssSampler

    with (STAGE / "materiality.SPENT").open("x"):
        pass
    with (STAGE / "materiality.json").open("x") as destination:
        started = time.monotonic() - 2.345914905
        report: dict[str, Any] = dict(
            complete=False,
            error=None,
            updates=[],
            groups=[],
            cases=[],
            native_admitted=False,
            validated_updates=0,
            prior_attempts=dict(
                complete=False,
                forbidden=1,
                seconds=2.345914905,
                host_seconds=7.7717076,
                peak_bytes=47501312,
                input_reads=3,
                model_restores=1,
                native_work=0,
            ),
            clock_accounting="separate private clock plus original paid2.345914905s; not resumed old authority",
        )
        held = {key: report[key] for key in ("updates", "groups", "cases")}
        seals: dict[str, list] = {key: [] for key in held}
        fixed_evidence: dict[str, tuple[Any, str]] = {}
        original_open = Path.open
        opens = {row[0]: 0 for row in INPUTS}
        with ProcessRssSampler(interval_seconds=0.02) as memory:
            meter = Meter(started, memory)
            verify = lambda: meter.check()

            def wrap(
                owner,
                name,
                key,
                ack,
                *,
                row_index=None,
                sensitive=False,
                payload=False,
                cleanup=False,
                defer_check=False,
            ):
                original = getattr(owner, name)

                def call(*args, **options):
                    if cleanup:
                        meter.counts[key] += 1
                    else:
                        meter.charge(key)
                        if sensitive:
                            verify()
                    if row_index is not None:
                        meter.charge(row_index[0], len(args[row_index[1]]))

                    def acknowledge(value):
                        meter.counts[ack] += 1
                        if payload:
                            meter.counts["known_state_copy_bytes"] += sum(
                                a.nbytes for a in value.parameters + value.velocity
                            )

                    return paid_return(
                        lambda: original(*args, **options),
                        acknowledge,
                        meter.check,
                        defer_check=defer_check or cleanup,
                    )

                setattr(owner, name, call)

            def forbidden(*args, **options):
                if args and isinstance(args[0], Path):
                    report["refused_path"] = str(args[0])
                meter.charge("forbidden")

            class Reader:
                def __init__(self, handle):
                    self.handle = handle

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return self.handle.__exit__(*args)

                def read(self, size):
                    if type(size) is not int or not 0 <= size <= 512 * 1024 + 1:
                        raise ValueError("bounded binary input read required")
                    meter.charge("reads")
                    raw = self.handle.read(size)
                    meter.counts["read_returns"] += 1
                    meter.counts["read_bytes"] += len(raw)
                    meter.check()
                    return raw

            def open_path(path, *args, **options):
                actual = path.resolve()
                if actual in opens:
                    if args != ("rb",) or options:
                        raise ValueError("inputs require bounded binary IO")
                    opens[actual] += 1
                    if opens[actual] > next(row[3] for row in INPUTS if row[0] == actual):
                        forbidden()
                    return Reader(original_open(path, *args, **options))
                return original_open(path, *args, **options)

            def audit(event, args):
                if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
                    return
                if isinstance(args[1], str) and not any(c in args[1] for c in ("r", "+")):
                    return
                path = Path(os.fsdecode(args[0])).resolve()
                if path in opens:
                    return
                if path.is_relative_to(ROOT / "artifacts"):
                    if not admitted_artifact_read(path):
                        forbidden(path)
                elif path.is_relative_to(ROOT / "examples") and path.suffix == ".json":
                    forbidden(path)

            setattr(Path, "open", open_path)
            sys.addaudithook(audit)
            try:
                import numpy as np
                from src.adapters import numpy_continuous_bc as bp
                from src.adapters import taskspace_memory_demo as demo
                from src.core import continuous_bc as core
                from src.core import continuous_bc_diagnostics as diagnostic
                from src.core import continuous_command_fidelity as commands
                from src.core.cube_taskspace_state import cube_taskspace_spec
                from src.core.continuous_demonstration import continuous_training_pairs
                from src.core.learner_ports import TrainingUpdateFailed
                from scripts import push_cube_correction_weights as weighting

                if (
                    sys.version_info[:3] != (3, 12, 3)
                    or np.__version__ != "1.26.4"
                    or Path.cwd().resolve() != ROOT
                ):
                    raise RuntimeError("fixed producer environment/cwd differs")
                report.update(python=sys.version, numpy=np.__version__)
                pins_table = json.loads((STAGE / "materiality-pins.json").read_text())

                def pins():
                    meter.check()
                    for relative, digest in pins_table.items():
                        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != digest:
                            raise RuntimeError("source changed: " + relative)
                    return len(pins_table)

                report["pins_before"] = pins()
                restore = runpy.run_path(str(RESTORE), run_name="reuse_typed_restore")
                state_record = restore["state_record"]
                model_generator = np.random.default_rng
                for owner, name in (
                    (bp.NumpyContinuousBCLearner, "__init__"),
                    (bp.NumpyContinuousBCLearner, "train_batch"),
                    (bp.NumpyContinuousBCLearner, "train_head_gauss_newton_batch"),
                    (bp.NumpyContinuousBCLearner, "restore_state"),
                    (np.random, "default_rng"),
                ):
                    setattr(owner, name, forbidden)
                wrap(bp.NumpyContinuousBCLearner, "fork", "forks", "fork_returns")
                wrap(
                    bp.NumpyContinuousBCLearner,
                    "snapshot_state",
                    "snapshots",
                    "snapshot_returns",
                    payload=True,
                )
                wrap(bp, "_snapshot", "validators", "validator_returns", payload=True)
                wrap(
                    core,
                    "_forward",
                    "forwards",
                    "forward_returns",
                    row_index=("forward_rows", 0),
                    sensitive=True,
                )
                wrap(
                    core,
                    "continuous_bc_loss_and_gradients",
                    "gradients",
                    "gradient_returns",
                    row_index=("gradient_rows", 0),
                    sensitive=True,
                )
                wrap(np.linalg, "lstsq", "solves", "solve_returns", sensitive=True)
                wrap(
                    bp.NumpyContinuousBCLearner,
                    "train_full_gauss_newton_batch",
                    "updates",
                    "update_returns",
                    row_index=("update_rows", 1),
                    defer_check=True,
                )
                wrap(
                    diagnostic,
                    "continuous_input_target_consistency",
                    "consistency",
                    "consistency_returns",
                )
                wrap(commands, "continuous_command_fidelity", "commands", "command_returns")
                original_bundle = read_bound(*INPUTS[0][:3])
                original_export = read_bound(*INPUTS[1][:3])
                episodes, _, provenance = demo._admit(demo.load_bundle(BUNDLE))
                named = dict(zip(demo.TRAINING_GROUPS, episodes, strict=True))
                groups = tuple((key, named[key]) for key in weighting.COMPLETE_B22_GROUPS)
                episodes = weighting._own_complete_b22_groups(groups)
                raw_weights, recipe = weighting.build_complete_b22_correction_weights(groups)
                batches = tuple(
                    tuple(
                        np.asarray(v, dtype=np.float64)
                        for v in continuous_training_pairs(e, role="train")
                    )
                    for e in episodes
                )
                features = np.concatenate([v[0] for v in batches])
                targets = np.concatenate([v[1] for v in batches])
                weights = np.asarray(raw_weights, dtype=np.float64)
                input_seal = encoded([asdict(e) for e in episodes])
                array_seals = (features.copy(), targets.copy(), weights.copy())
                recipe_seal = encoded(recipe)
                value = json.loads(original_export)
                if value.get("source_actual_sha256") != ORIGIN:
                    raise RuntimeError("qualified fitted origin differs")
                record = value["final_state"]
                record_seal = encoded(record)
                source = restore["restore"](record, bp, np, cube_taskspace_spec())
                report["restorations_total"] = 2
                source_owners = source._full_source_owners()
                source_before = source.snapshot_state()
                source._require_full_source(source_before, source_owners)
                if encoded(state_record(source_before)) != record_seal:
                    raise RuntimeError("first source read differs from original checkpoint")
                candidate = source.fork()
                latest_owners = candidate._full_source_owners()
                latest = candidate.snapshot_state()
                candidate._require_full_source(latest, latest_owners)
                if encoded(state_record(latest)) != record_seal:
                    raise RuntimeError("first private fork differs from original checkpoint")

                def guard():
                    meter.check()
                    source._require_full_source(source_before, source_owners)
                    candidate._require_full_source(latest, latest_owners)
                    for key in held:
                        require_prefix(report.get(key), held[key], seals[key])
                    for key, (native, seal) in fixed_evidence.items():
                        if report.get(key) is not native or encoded(native) != seal:
                            raise RuntimeError("preceding fixed evidence changed: " + key)
                    if (
                        encoded([asdict(e) for e in episodes]) != input_seal
                        or encoded(recipe) != recipe_seal
                    ):
                        raise RuntimeError("original TRAIN episode/weight evidence changed")
                    if any(
                        not np.array_equal(a, b)
                        for a, b in zip((features, targets, weights), array_seals, strict=True)
                    ):
                        raise RuntimeError("owned training arrays changed")
                    if (
                        encoded(state_record(source_before)) != record_seal
                        or encoded(record) != record_seal
                    ):
                        raise RuntimeError("original checkpoint record changed")

                verify = guard
                guard()
                report.update(
                    recipe=recipe,
                    provenance=provenance,
                    inherited_updates=64,
                    inherited_training_examples=14080,
                )
                summary = dict(CONSISTENCY_EVIDENCE)
                require_native_consistency(summary)
                report["consistency"] = summary
                report["consistency_admission"] = (
                    "native-equivalent raw discrepancy retained; no exact interpolation prerequisite"
                )
                report["new_consistency_calls"] = 0
                fixed_evidence["consistency"] = (summary, encoded(summary))
                report["pins_before_fit"] = pins()
                for index in range(1, 17):
                    guard()
                    try:
                        result = candidate.train_full_gauss_newton_batch(
                            features, targets, row_weights=weights
                        )
                    except TrainingUpdateFailed as failed:
                        report["fit_stop"] = dict(error=str(failed), work=failed.work)
                        fixed_evidence["fit_stop"] = (
                            report["fit_stop"],
                            encoded(report["fit_stop"]),
                        )
                        if ordinary_rejection(failed):
                            guard()
                            break
                        raise
                    # Scalar ACK/counters precede any getter/budget check: an
                    # accepted commit may have returned just after a deadline.
                    receipt = dict(
                        index=index,
                        before=result.diagnostic.value,
                        after=result.loss_after,
                        step_norm=result.step_norm,
                        work=result.work,
                        completed_updates=candidate._state.completed_updates,
                        training_examples=candidate._state.training_examples,
                    )
                    seal_record(held["updates"], seals["updates"], receipt)
                    if type(result) is not bp.FullGaussNewtonTrainingResult:
                        raise RuntimeError("full fit returned wrong result type")
                    require_update(receipt, index)
                    if result.diagnostic.definition != core.WEIGHTED_MIXED_OBJECTIVE:
                        raise RuntimeError("original weighted mixed objective differs")
                    latest_owners = candidate._full_source_owners()
                    latest = candidate.snapshot_state()
                    guard()
                    report["validated_updates"] = index
                report["fit_complete"] = True
                if not report["updates"]:
                    raise RuntimeError("zero accepted proposals; no new native endpoint")
                for (name, episode), (x, y) in zip(groups, batches, strict=True):
                    guard()
                    observed = core.continuous_bc_loss_and_gradients(
                        x, y, latest.parameters, episode.spec, binary_gripper_axis=3
                    )
                    fidelity = commands.continuous_command_fidelity(
                        observed.predictions,
                        y,
                        episode.spec,
                        tuple("initial" if i == 0 else "remainder" for i in range(len(y))),
                        binary_gripper_axis=3,
                    )
                    seal_record(
                        held["groups"],
                        seals["groups"],
                        dict(
                            name=name,
                            episode_id=episode.episode_id,
                            role=episode.role,
                            rows=len(y),
                            objective=observed.loss,
                            normalized_half_mse=float(np.mean((observed.predictions - y) ** 2) / 2),
                            commands=fidelity,
                        ),
                    )
                    guard()
                memory.sample()
                report["fit_and_diagnosis_seconds"] = time.monotonic() - started
                report["fit_and_diagnosis_peak_bytes"] = memory.peak_bytes
                if (
                    report["fit_and_diagnosis_seconds"] > 90
                    or not memory.peak_bytes
                    or memory.peak_bytes > 512 * 1024**2
                ):
                    raise RuntimeError("prospective fit-stage wall/RSS gate exceeded")
                report["final_state"] = state_record(latest)
                final_seal = encoded(report["final_state"])
                fixed_evidence["final_state"] = (report["final_state"], final_seal)
                # SDK reset RNG is a separate fixed native cost. Model fitting
                # used no RNG; do not prevent the established simulator seeding.
                np.random.default_rng = model_generator
                from scripts.push_cube_continuation_study import roll_push
                from scripts.maniskill_continuous_smoke import run_frozen_rollout
                from src.infra.maniskill_continuous import ManiSkillPickCubeEpisode
                from src.infra.maniskill_push_cube import ManiSkillPushCubeEpisode
                from src.core.pick_cube_taskspace_history import PickCubeTaskSpaceHistoryRecipe

                for port in (ManiSkillPushCubeEpisode, ManiSkillPickCubeEpisode):
                    # Let the caller own the scene before a late refusal, so
                    # its existing finally can close the returned resource.
                    wrap(port, "__init__", "creations", "creation_returns", defer_check=True)
                    wrap(port, "step", "controls", "control_returns")
                    wrap(port, "close", "closes", "close_returns", cleanup=True)
                report["pins_before_native"] = pins()
                guard()
                report["native_admitted"] = True
                for task, seed in (("push", 17), ("pick", 17), ("pick", 19), ("pick", 20)):
                    guard()
                    result = (
                        roll_push(candidate, label="full-network-fixed17", seed=seed)
                        if task == "push"
                        else run_frozen_rollout(
                            STAGE / f"materiality-pick-{seed}.json",
                            learner=candidate,
                            train_seed=seed,
                            action_history_recipe=PickCubeTaskSpaceHistoryRecipe(),
                        ).report
                    )
                    seal_record(
                        held["cases"], seals["cases"], dict(task=task, seed=seed, result=result)
                    )
                    require_native(result, task, seed)
                    guard()
                    if encoded(report["final_state"]) != final_seal:
                        raise RuntimeError("final state evidence changed")
                    if (
                        task == "pick"
                        and (STAGE / f"materiality-pick-{seed}.json").stat().st_size > 1024**2
                    ):
                        raise RuntimeError("Pick trace exceeds1MiB")
                for row, initial in zip(INPUTS, (original_bundle, original_export), strict=True):
                    if read_bound(*row[:3]) != initial:
                        raise RuntimeError("input bytes changed after work")
                guard()
                report["pins_after"] = pins()
                if meter.counts["creation_returns"] != 4 or meter.counts["close_returns"] < 4:
                    raise RuntimeError("four complete native lifetimes required")
                report["source_unchanged"] = True
                report["complete"] = True
            except Exception as error:
                report["error"] = f"{type(error).__name__}: {error}"
            finally:
                setattr(Path, "open", original_open)
                for key in held:
                    try:
                        require_prefix(report.get(key), held[key], seals[key])
                    except Exception as corrupted:
                        report["complete"] = False
                        report["paid_prefix_error"] = str(corrupted)
                    report[key] = restored_prefix(seals[key])
                for key, (native, seal) in fixed_evidence.items():
                    try:
                        exact = report.get(key) is native and encoded(native) == seal
                    except Exception:
                        exact = False
                    if not exact:
                        report["complete"] = False
                        report["paid_fixed_evidence_error"] = key
                    report[key] = json.loads(seal)
                paid = [item["work"] for item in report["updates"]]
                if "fit_stop" in report:
                    paid.append(report["fit_stop"]["work"])
                report["selected_fit_numeric_work"] = {
                    key: sum(item.get(key, 0) for item in paid)
                    for key in (
                        "gradient_requests",
                        "gradient_returns",
                        "jacobian_values",
                        "curvature_values",
                        "gram_values",
                        "solve_attempts",
                        "solve_returns",
                        "solve_input_values",
                        "known_dense_macs",
                        "known_numeric_bytes",
                        "published_updates",
                    )
                }
                memory.sample()
                report.update(
                    work=meter.counts,
                    seconds=time.monotonic() - started,
                    peak_bytes=memory.peak_bytes,
                    permanent_stop=meter.stopped,
                )
                report["new_process_seconds"] = report["seconds"] - 2.345914905
                report["work_new"] = {
                    key: value - PRIOR_WORK.get(key, 0) for key, value in meter.counts.items()
                }
                report["cumulative_peak_bytes"] = max(47501312, memory.peak_bytes or 0)
                report["budget_ok"] = (
                    report["seconds"] <= 145
                    and 0 < (memory.peak_bytes or 0) <= 2 * 1024**3
                    and meter.stopped is None
                    and all(
                        type(meter.counts[k]) is int and 0 <= meter.counts[k] <= cap
                        for k, cap in LIMITS.items()
                    )
                )
                if not report["budget_ok"]:
                    report["complete"] = False
                payload = encoded(report)
                if len(payload.encode()) > 2 * 1024**2:
                    raise RuntimeError("report exceeds2MiB; failed/spent")
                destination.write(payload + "\n")
                print(
                    encoded(
                        {
                            key: report[key]
                            for key in (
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
