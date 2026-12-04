"""One source-frozen read-only TRAIN diagnosis, using existing qualified helpers."""

from dataclasses import asdict
from copy import deepcopy
import hashlib
import json
import os
import runpy
from pathlib import Path
import sys
import time
from typing import Any
from types import SimpleNamespace

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]
sys.path.insert(0, str(ROOT))
RESTORE = ROOT / "artifacts/runs/complete-b22-neural-study-20261101/pick-continuation/run.py"
BUNDLE = ROOT / "examples/taskspace_memory/episodes.json"
EXPORT = ROOT / "artifacts/runs/complete-b22-neural-study-20261101/FITTED-STATE.json"
INPUTS = (
    (BUNDLE, 166439, "f8086cca0919d3bee24ccd166c10c0153b103c9b40c34594c117d8c76bbaeb6b", 3),
    (EXPORT, 54461, "1d1df3dcf0d608a97aed745ca89165abd4c860f734886dba801adaaadd4a6b43", 2),
)
ORIGIN = "9ae55c0d6aaf23481ba65acc39e2608773c0e696d5b7149a21d042d16363cc58"
LIMITS = dict(
    restorations=1,
    restoration_returns=1,
    forks=4,
    fork_returns=4,
    predictions=7,
    prediction_returns=7,
    prediction_rows=220,
    forwards=7,
    forward_returns=7,
    forward_rows=220,
    dense_macs=225280,
    commands=7,
    command_returns=7,
    conversions=1760,
    conversion_returns=1760,
    snapshots=65536,
    snapshot_returns=65536,
    validators=65536,
    validator_returns=65536,
    known_copy_bytes=256 * 1024**2,
    reads=5,
    read_returns=5,
    bytes=1024**2,
    forbidden=0,
    validation_packs=4096,
    validation_pack_returns=4096,
    validation_values=16384,
    packed_numeric_bytes=128 * 1024,
)


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def phase_payload(value):
    return json.loads(encoded(value))


def read_bound(path, size, digest):
    with path.open("rb") as handle:
        raw = handle.read(size + 1)
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("declared input bytes differ: " + path.name)
    return raw


def native_identity(owner):
    state, policy = owner._state, owner._policy
    identities = (
        state,
        policy,
        state.policy,
        state.parameters,
        state.velocity,
        *state.parameters,
        *state.velocity,
    )
    for config in (policy, state.policy):
        declared = config.spec
        identities += (
            declared,
            declared.action_units,
            declared.lower_bounds,
            declared.upper_bounds,
        )
    return identities


def require_frozen(owner, identities, seal, adapter, state_record):
    def identity_exact():
        if any(a is not b for a, b in zip(native_identity(owner), identities, strict=True)):
            raise RuntimeError("original native nested owner was replaced")

    identity_exact()
    observed = owner.snapshot_state()
    identity_exact()
    if encoded(state_record(observed)) != seal:
        raise RuntimeError("public snapshot differs from original frozen record")
    native = adapter._snapshot(owner._state, owner._policy)
    identity_exact()
    if encoded(state_record(native)) != seal:
        raise RuntimeError("native state differs from original frozen record")


def record_return(counts, ack, value, check, *, payload=False):
    counts[ack] += 1
    if payload:
        counts["known_copy_bytes"] += sum(v.nbytes for v in value.parameters + value.velocity)
    check()
    return value


def packed_value(pack, counts, charge, check, fmt, *values):
    if fmt == "<f":
        charge("conversions")
        ack = "conversion_returns"
    elif fmt in ("=f", "<4f"):
        charge("validation_packs")
        charge("validation_values", len(values))
        ack = "validation_pack_returns"
    else:
        raise ValueError("undeclared native packing format")
    raw = pack(fmt, *values)
    counts[ack] += 1
    counts["packed_numeric_bytes"] += len(raw)
    check()
    return raw


def observe_groups(owner, groups, verify, *, diagnose, command):
    """Seven immutable paid residual/command pairs, no source or model export."""
    import numpy as np
    from scripts.push_cube_correction_weights import _own_complete_b22_groups
    from src.app.probe_return_phase import paid_report_guard

    episodes = _own_complete_b22_groups(groups)
    owned = tuple((name, episode) for (name, _), episode in zip(groups, episodes, strict=True))
    input_seal = encoded([asdict(episode) for _, episode in owned])
    report: dict[str, Any] = dict(
        complete=False,
        error=None,
        records=[],
        attempted=[],
        returned=[],
        prediction_capture_numeric_bytes=0,
    )
    records = report["records"]
    proofs: list[Any] = []
    captures: list[Any] = []
    attempts, returns = [], []

    def check():
        verify()
        if report["records"] is not records or len(records) != len(proofs):
            raise RuntimeError("paid diagnostic prefix holder changed")
        if encoded([asdict(episode) for _, episode in owned]) != input_seal:
            raise RuntimeError("owned TRAIN inputs changed")
        for actual, (original, witness, _, native, seal) in zip(records, proofs, strict=True):
            if actual is not original:
                raise RuntimeError("paid diagnostic record replaced")
            witness()
            if native is not None and encoded(asdict(native)) != seal:
                raise RuntimeError("paid native residual return changed")
        for prediction, target, before_prediction, before_target in captures:
            if (
                prediction.dtype != np.float64
                or target.dtype != np.float64
                or not np.array_equal(prediction, before_prediction)
                or not np.array_equal(target, before_target)
            ):
                raise RuntimeError("captured TRAIN prediction or targets changed")

    def publish(name, episode, kind, payload, native=None):
        row = dict(
            group=name,
            episode_id=episode.episode_id,
            context=episode.context,
            role=episode.role,
            rows=len(episode.transitions),
            kind=kind,
            payload=payload,
        )
        witness, trusted = paid_report_guard(row)
        records.append(row)
        proofs.append((row, witness, trusted, native, encoded(payload)))
        returns.append((name, kind))

    try:
        for name, episode in owned:
            check()
            captured: list[Any] = []
            rows = len(episode.transitions)
            stages = tuple("initial" if index == 0 else "remainder" for index in range(rows))

            def capture(native, prediction, target, labels):
                if captured or labels != stages:
                    raise RuntimeError("residual capture repeated or reordered")
                captured.append((native, prediction, target))
                captures.append((prediction, target, prediction.copy(), target.copy()))
                report["prediction_capture_numeric_bytes"] += prediction.nbytes + target.nbytes
                publish(name, episode, "residual", asdict(native), native)

            attempts.append((name, "residual"))
            result = diagnose(owner, episode, stages, prediction_observer=capture)
            check()
            if len(captured) != 1 or captured[0][0] is not result:
                raise RuntimeError("returned residual differs from captured paid prediction")
            receipt = (
                result.prediction_calls,
                result.prediction_rows,
                result.prediction_values,
                result.prediction_bytes,
            )
            if any(type(value) is not int for value in receipt) or receipt != (
                1,
                rows,
                4 * rows,
                32 * rows,
            ):
                raise RuntimeError("residual prediction receipt differs from original rows")
            _, prediction, target = captured[0]
            attempts.append((name, "command"))
            value = command(prediction, target, episode.spec, stages, binary_gripper_axis=3)
            publish(name, episode, "command", value)
            check()
            expected = dict(
                conversion_attempts=8 * rows,
                conversion_returns=8 * rows,
                equality_comparisons=4 * rows,
                absolute_error_coordinates=4 * rows,
                translation_direction_comparisons=3 * rows,
                gripper_margin_products=rows,
                gripper_sign_classifications=rows,
                known_owned_numeric_bytes=160 * rows,
            )
            if value.get("work") != expected or any(
                type(v) is not int for v in value["work"].values()
            ):
                raise RuntimeError("per-call command work differs from paid row contract")
        check()
        report["complete"] = len(records) == 14
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        report["records"] = [deepcopy(proof[2]) for proof in proofs]
    report["attempted"], report["returned"] = attempts, returns
    report["unreturned_operation_work_unknown"] = attempts != returns
    return deepcopy(report)


def main():
    from src.shared.process_memory import ProcessRssSampler

    with (STAGE / "case.SPENT").open("x"):
        pass
    started = time.monotonic()
    report: dict[str, Any] = dict(complete=False, error=None, diagnosis=None)
    counts = dict.fromkeys(LIMITS, 0)
    opens = {row[0]: 0 for row in INPUTS}
    stopped = None
    trusted_diagnosis = None
    with ProcessRssSampler(interval_seconds=0.02) as memory:

        def check():
            nonlocal stopped
            if stopped is None:
                excess = next((key for key in LIMITS if counts[key] > LIMITS[key]), None)
                if excess is not None:
                    stopped = "permanent cap:" + excess
                elif time.monotonic() - started >= 60:
                    stopped = "permanent60s workstop"
                elif not memory.peak_bytes or memory.peak_bytes > 512 * 1024**2:
                    stopped = "missing/excess512MiB RSS"
            if stopped:
                raise RuntimeError(stopped)

        def charge(key, amount=1):
            nonlocal stopped
            check()
            counts[key] += amount
            if counts[key] > LIMITS[key]:
                stopped = "permanent cap:" + key
            check()

        def forbidden(*args, **kwargs):
            charge("forbidden")

        def audit(event, args):
            if event == "import" and str(args[0]).split(".")[0] in (
                "torch",
                "mani_skill",
                "sapien",
                "gymnasium",
                "transformers",
            ):
                forbidden()
            if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
                return
            if isinstance(args[1], str) and not any(c in args[1] for c in ("r", "+")):
                return
            path = Path(os.fsdecode(args[0])).resolve()
            if (
                path.is_relative_to(ROOT / "artifacts")
                and not path.is_relative_to(STAGE)
                and path != EXPORT
                and path != RESTORE
            ):
                forbidden()
            if (
                path.is_relative_to(ROOT)
                and path.suffix == ".json"
                and not path.is_relative_to(STAGE)
                and path not in opens
            ):
                forbidden()

        original_open = Path.open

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
                charge("reads")
                raw = self.handle.read(size)
                counts["read_returns"] += 1
                counts["bytes"] += len(raw)
                charge("bytes", 0)
                return raw

        def open_path(path, *args, **options):
            resolved = path.resolve()
            if resolved in opens:
                if args != ("rb",) or options:
                    raise ValueError("declared inputs require bounded binary IO")
                opens[resolved] += 1
                if opens[resolved] > next(row[3] for row in INPUTS if row[0] == resolved):
                    forbidden()
                return Reader(original_open(path, *args, **options))
            return original_open(path, *args, **options)

        def wrap(owner, name, key, ack, rows=False, payload=False):
            original = getattr(owner, name)

            def call(*args, **options):
                charge(key)
                if rows:
                    charge("prediction_rows", len(args[1]))
                value = original(*args, **options)
                return record_return(counts, ack, value, check, payload=payload)

            setattr(owner, name, call)

        def pins():
            values = json.loads((STAGE / "source-pins.json").read_text())
            for path, digest in values.items():
                if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
                    raise RuntimeError("source changed:" + path)
            return len(values)

        sys.addaudithook(audit)
        setattr(Path, "open", open_path)
        try:
            import numpy as np
            from src.adapters import numpy_continuous_bc as bp
            from src.adapters import continuous_phase_readouts as phase
            from src.adapters import continuous_learnability_modes as modes
            from src.adapters import taskspace_memory_demo as demo
            from src.core import continuous_bc as core
            from src.core import continuous_command_fidelity as commands
            from src.core.cube_taskspace_state import cube_taskspace_spec
            from scripts.push_cube_correction_weights import COMPLETE_B22_GROUPS

            if (
                sys.version_info[:3] != (3, 12, 3)
                or np.__version__ != "1.26.4"
                or Path.cwd().resolve() != ROOT
            ):
                raise RuntimeError("declared producer environment/cwd differs")
            report.update(python=sys.version, numpy=np.__version__, pins_before=pins())
            # Execute the existing .py source without loading an unpinned cached
            # artifact bytecode file. Its __main__ experiment is never invoked.
            restore_module = SimpleNamespace(
                **runpy.run_path(str(RESTORE), run_name="qualified_prior_restore")
            )
            for owner, name in (
                (bp.NumpyContinuousBCLearner, "__init__"),
                (bp.NumpyContinuousBCLearner, "train_batch"),
                (bp.NumpyContinuousBCLearner, "restore_state"),
                (core, "continuous_bc_loss_and_gradients"),
                (modes, "diagnose_conditioning"),
                (np.random, "default_rng"),
                (np.linalg, "svd"),
                (np.linalg, "lstsq"),
            ):
                setattr(owner, name, forbidden)
            wrap(bp.NumpyContinuousBCLearner, "fork", "forks", "fork_returns")
            wrap(bp.NumpyContinuousBCLearner, "snapshot_state", "snapshots", "snapshot_returns")
            wrap(
                bp.NumpyContinuousBCLearner,
                "predict",
                "predictions",
                "prediction_returns",
                rows=True,
            )
            for module, name in (
                (bp, "_snapshot"),
                (phase, "own_bc_snapshot"),
                (modes, "own_bc_snapshot"),
                (demo, "_snapshot"),
            ):
                wrap(module, name, "validators", "validator_returns", payload=True)
            forward = core._forward

            def forwarded(x, *args):
                charge("forwards")
                charge("forward_rows", len(x))
                charge("dense_macs", len(x) * 1024)
                value = forward(x, *args)
                counts["forward_returns"] += 1
                return value

            setattr(core, "_forward", forwarded)
            pack = commands.struct.pack

            def packed(fmt, *values):
                return packed_value(pack, counts, charge, check, fmt, *values)

            setattr(commands.struct, "pack", packed)
            wrap(commands, "continuous_command_fidelity", "commands", "command_returns")
            initial_bundle = read_bound(*INPUTS[0][:3])
            export_bytes = read_bound(*INPUTS[1][:3])
            bundle = demo.load_bundle(BUNDLE)
            episodes, _, provenance = demo._admit(bundle)
            named = dict(zip(demo.TRAINING_GROUPS, episodes, strict=True))
            groups = tuple((name, named[name]) for name in COMPLETE_B22_GROUPS)
            value = json.loads(export_bytes)
            if value.get("source_actual_sha256") != ORIGIN:
                raise RuntimeError("qualified export origin differs")
            record = value["final_state"]
            record_seal = encoded(record)
            charge("restorations")
            owner = restore_module.restore(record, bp, np, cube_taskspace_spec())
            counts["restoration_returns"] += 1
            identity = native_identity(owner)
            data_seal = encoded([asdict(e) for _, e in groups])
            diagnosis = None
            diagnosis_witness = None

            def guard():
                check()
                require_frozen(owner, identity, record_seal, bp, restore_module.state_record)
                if encoded(record) != record_seal:
                    raise RuntimeError("original restored state or record changed")
                if encoded([asdict(e) for _, e in groups]) != data_seal:
                    raise RuntimeError("original TRAIN inputs changed")
                if diagnosis_witness is not None:
                    if report["diagnosis"] is not diagnosis:
                        raise RuntimeError("paid diagnosis holder replaced")
                    diagnosis_witness()

            def observer(detached, metadata):
                nonlocal diagnosis, diagnosis_witness, trusted_diagnosis
                from src.app.probe_return_phase import paid_report_guard

                identities = native_identity(detached)

                def verify():
                    guard()
                    require_frozen(
                        detached, identities, record_seal, bp, restore_module.state_record
                    )

                diagnosis = observe_groups(
                    detached,
                    groups,
                    verify,
                    diagnose=modes.diagnose_residual,
                    command=commands.continuous_command_fidelity,
                )
                report["diagnosis"] = diagnosis
                diagnosis_witness, trusted_diagnosis = paid_report_guard(diagnosis)
                if not diagnosis["complete"]:
                    raise RuntimeError("TRAIN diagnosis incomplete:" + str(diagnosis["error"]))
                return phase_payload(diagnosis)

            phase_readout = phase.PhaseReadouts(observer)
            try:
                phase_readout.observe(
                    owner,
                    dict(checkpoint_index=0, phase="initial", updates=64, training_examples=14080),
                    guard,
                )
            finally:
                report["phase_readouts"] = phase_readout.report
            guard()
            for path, initial in ((BUNDLE, initial_bundle), (EXPORT, export_bytes)):
                if read_bound(path, len(initial), hashlib.sha256(initial).hexdigest()) != initial:
                    raise RuntimeError("qualified inputs changed after diagnosis")
            report.update(
                source_unchanged=True,
                restored_counters=dict(completed_updates=64, training_examples=14080),
                provenance=provenance,
                export_sha256=INPUTS[1][2],
                origin_sha256=ORIGIN,
                pins_after=pins(),
                complete=True,
            )
        except Exception as error:
            report.update(complete=False, error=f"{type(error).__name__}: {error}")
            if trusted_diagnosis is not None:
                report["diagnosis"] = trusted_diagnosis
        memory.sample()
        report.update(
            counts=counts,
            per_file_opens={str(k): v for k, v in opens.items()},
            seconds=time.monotonic() - started,
            peak_bytes=memory.peak_bytes,
            permanent_stop=stopped,
        )
        setattr(Path, "open", original_open)
        raw = encoded(report).encode() + b"\n"
        if len(raw) > 512 * 1024:
            raise RuntimeError("result exceeds512KiB")
        with (STAGE / "actual.json").open("xb") as destination:
            destination.write(raw)
        print(
            encoded(
                {
                    key: report[key]
                    for key in (
                        "complete",
                        "error",
                        "counts",
                        "seconds",
                        "peak_bytes",
                        "permanent_stop",
                    )
                }
            )
        )
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
