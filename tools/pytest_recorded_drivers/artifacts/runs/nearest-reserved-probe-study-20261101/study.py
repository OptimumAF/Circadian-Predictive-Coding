"""ONE counted memory preparation and isolated reserved23→score24 probe."""

from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]
sys.path.insert(0, str(ROOT))
INPUTS = (
    (
        ROOT / "artifacts/runs/push-memory-control-20261021/run.json",
        595227,
        "0ee63292661295619d485b074d7d617619c136ae026bcdb4294712c8f34e5dae",
        3,
    ),
    (
        ROOT / "artifacts/runs/state-readiness-acquisition-20261020/teacher-19.json",
        66627,
        "36addcef50a41a7ad1acf92d401645d89b2cdb8f53a88fba7cb421d89c9edc4a",
        3,
    ),
    (
        ROOT / "artifacts/runs/reserved-robot-probe-input-native-20261020/probe_train-model.json",
        10160,
        "31fd5af02bf6646e9a945fb20b0548571a93378f0144fbe9a0021df9d028fcb0",
        5,
    ),
    (
        ROOT / "artifacts/runs/reserved-robot-probe-input-native-20261020/probe_test-model.json",
        10153,
        "cefe95a9fcbb36d13ff7111fc0bdb2650b7d9e5cd4891609924fed069a932194",
        5,
    ),
)
LIMITS = dict(
    inits=1,
    init_returns=1,
    appends=8,
    append_rows=238,
    append_returns=8,
    predictions=8,
    query_rows=140,
    candidates=32060,
    features=384720,
    prediction_returns=8,
    forks=64,
    fork_returns=64,
    snapshots=65536,
    snapshot_returns=65536,
    validators=65536,
    validator_returns=65536,
    known_copy_bytes=512 * 1024**2,
    opens=16,
    read_attempts=16,
    read_returns=16,
    bytes=3 * 1024**2,
    forbidden=0,
)


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


class Meter:
    def __init__(self, started, memory):
        self.started, self.memory = started, memory
        self.counts = dict.fromkeys(LIMITS, 0)
        self.file_opens = {str(row[0]): 0 for row in INPUTS}
        self.stopped = None

    def check(self):
        if self.stopped is None:
            if time.monotonic() - self.started >= 35:
                self.stopped = "35-second permanent workstop"
            elif not self.memory.peak_bytes or self.memory.peak_bytes > 768 * 1024**2:
                self.stopped = "RSS unavailable/exceeds768MiB"
        if self.stopped is not None:
            raise RuntimeError(self.stopped)

    def charge(self, key, amount=1):
        self.check()
        self.counts[key] += amount
        if self.counts[key] > LIMITS[key]:
            self.stopped = "permanent cap: " + key
            raise RuntimeError(self.stopped)

    def admit_open(self, path):
        self.charge("opens")
        self.file_opens[str(path)] += 1
        maximum = next(row[3] for row in INPUTS if row[0] == path)
        if self.file_opens[str(path)] > maximum:
            self.stopped = "permanent per-source open cap"
            raise RuntimeError(self.stopped)


class CountedReader:
    def __init__(self, handle, meter):
        self.handle, self.meter = handle, meter

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self.handle.__exit__(*args)

    def read(self, size):
        if type(size) is not int or not 0 <= size <= 2 * 1024**2 + 1:
            raise ValueError("declared bounded binary read required")
        self.meter.charge("read_attempts")
        raw = self.handle.read(size)
        # The delegate ACK is paid even if a later byte/cap check refuses.
        self.meter.counts["read_returns"] += 1
        self.meter.counts["bytes"] += len(raw)
        if self.meter.counts["bytes"] > LIMITS["bytes"]:
            self.meter.stopped = "permanent cap: bytes"
        self.meter.check()
        return raw


def wrap(meter, owner, name, key, returned=None, rows=None, payload=False):
    original = getattr(owner, name)

    def call(*args, **kwargs):
        meter.charge(key)
        if rows is not None:
            meter.charge(rows[0], len(args[rows[1]]))
        result = original(*args, **kwargs)
        if returned is not None:
            meter.counts[returned] += 1
        if payload:
            meter.counts["known_copy_bytes"] += (
                result.prototype_features.nbytes + result.prototype_actions.nbytes
            )
            if meter.counts["known_copy_bytes"] > LIMITS["known_copy_bytes"]:
                meter.stopped = "permanent cap: known_copy_bytes"
            meter.check()
        return result

    setattr(owner, name, call)


def audit(meter, event, args):
    if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    if isinstance(args[1], str) and not any(c in args[1] for c in ("r", "+")):
        return
    path = Path(os.fsdecode(args[0])).resolve()
    if (
        path.is_relative_to(ROOT / "artifacts")
        and not path.is_relative_to(STAGE)
        and path not in tuple(row[0] for row in INPUTS)
    ):
        meter.charge("forbidden")


def pins(values, meter):
    meter.check()
    for relative, expected in values:
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError("source changed: " + relative)
    return len(values)


def recheck_inputs(meter):
    for path, size, digest, _ in INPUTS:
        with path.open("rb") as handle:
            raw = handle.read(size + 1)
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
            raise RuntimeError("original input bytes changed: " + path.name)
    meter.check()


def main():
    from src.shared.process_memory import ProcessRssSampler

    with (STAGE / "case.SPENT").open("x"):
        pass
    with (STAGE / "actual.json").open("x") as destination:
        started = time.monotonic()
        report: dict[str, Any] = dict(complete=False, error=None, probe=None, preparation=None)
        with ProcessRssSampler(interval_seconds=0.02) as memory:
            meter = Meter(started, memory)
            sys.addaudithook(lambda event, args: audit(meter, event, args))
            original_open = Path.open

            def counted_open(path, *args, **kwargs):
                resolved = path.resolve()
                if resolved in tuple(row[0] for row in INPUTS):
                    if args != ("rb",) or kwargs:
                        raise ValueError("original source requires explicit bounded binary IO")
                    meter.admit_open(resolved)
                    return CountedReader(original_open(path, *args, **kwargs), meter)
                return original_open(path, *args, **kwargs)

            setattr(Path, "open", counted_open)
            try:
                import numpy as np
                from scripts.diagnose_pick19_memory import read_pick19_inputs
                from scripts.push_cube_reserved_probe_inputs import load_reserved_probe_inputs
                from src.adapters import continuous_stream_sequence as sequence
                from src.adapters import continuous_nearest_probe as nearest_probe
                from src.adapters.continuous_probe import run_continuous_probe
                from src.adapters import numpy_nearest_continuous_bc as nearest
                from src.adapters.numpy_continuous_bc import NumpyContinuousBCLearner
                from src.adapters.numpy_continuous_pc import NumpyContinuousPCLearner
                from src.core import continuous_bc as core
                from src.infra.maniskill_continuous import ManiSkillPickCubeEpisode
                from src.infra.maniskill_push_cube import ManiSkillPushCubeEpisode

                if np.__version__ != "1.26.4" or Path.cwd().resolve() != ROOT:
                    raise RuntimeError("declared NumPy/cwd differs")
                code_pins = tuple(json.loads((STAGE / "source-pins.json").read_text()).items())
                report["pins_before"] = pins(code_pins, meter)
                wrap(
                    meter,
                    nearest.NumpyNearestContinuousBCLearner,
                    "__init__",
                    "inits",
                    "init_returns",
                )
                wrap(
                    meter,
                    nearest.NumpyNearestContinuousBCLearner,
                    "train_batch",
                    "appends",
                    "append_returns",
                    ("append_rows", 1),
                )
                wrap(
                    meter, nearest.NumpyNearestContinuousBCLearner, "fork", "forks", "fork_returns"
                )
                wrap(
                    meter,
                    nearest.NumpyNearestContinuousBCLearner,
                    "snapshot_state",
                    "snapshots",
                    "snapshot_returns",
                )
                for module in (nearest, sequence, nearest_probe):
                    wrap(
                        meter, module, "_snapshot", "validators", "validator_returns", payload=True
                    )
                for owner, name in (
                    (NumpyContinuousBCLearner, "__init__"),
                    (NumpyContinuousPCLearner, "__init__"),
                    (core, "_forward"),
                    (core, "continuous_bc_loss_and_gradients"),
                    (np.linalg, "svd"),
                    (np.random, "default_rng"),
                    (sequence, "fit_training_standardization"),
                    (ManiSkillPickCubeEpisode, "__init__"),
                    (ManiSkillPushCubeEpisode, "__init__"),
                ):
                    wrap(meter, owner, name, "forbidden")
                original_predict = nearest.NumpyNearestContinuousBCLearner.predict_with_work

                def predict(owner, features):
                    meter.charge("predictions")
                    meter.charge("query_rows", len(features))
                    count = len(features) * owner._state.training_examples
                    meter.charge("candidates", count)
                    meter.charge("features", count * owner._policy.spec.observation_dim)
                    result = original_predict(owner, features)
                    meter.counts["prediction_returns"] += 1
                    return result

                nearest.NumpyNearestContinuousBCLearner.predict_with_work = predict
                data_work = dict(attempts=0, returns=0, bytes=0)
                b22, _, _, bank, _, receipt = read_pick19_inputs(work=data_work)
                loaded_plan, probe_receipts = load_reserved_probe_inputs()
                plan = replace(loaded_plan, diagnostics=False)
                records = bank + (("b22", b22),)
                by_name = dict(records)
                if tuple(len(e.transitions) for _, e in records) != (15, 50, 15, 18, 50, 50, 22):
                    raise RuntimeError("original220 coverage/order differs")
                input_value = encoded(
                    ([asdict(e) for _, e in records], asdict(plan), receipt, probe_receipts)
                )
                identities = tuple((e, e.spec, e.transitions, *e.transitions) for _, e in records)
                report["inputs"] = [
                    dict(
                        group=n,
                        episode_id=e.episode_id,
                        context=e.context,
                        role=e.role,
                        rows=len(e.transitions),
                    )
                    for n, e in records
                ]
                report["source_receipt"], report["probe_receipts"] = receipt, probe_receipts
                paid: list[tuple[str, Any, str]] = []

                def guard():
                    meter.check()
                    if (
                        encoded(
                            ([asdict(e) for _, e in records], asdict(plan), receipt, probe_receipts)
                        )
                        != input_value
                    ):
                        raise RuntimeError("original data/plan/receipts changed")
                    for (_, episode), expected in zip(records, identities, strict=True):
                        actual = (episode, episode.spec, episode.transitions, *episode.transitions)
                        if any(a is not b for a, b in zip(actual, expected, strict=True)):
                            raise RuntimeError("original source episode/rows replaced")
                    for key, original, value in paid:
                        if report.get(key) is not original or encoded(original) != value:
                            raise RuntimeError("preceding paid study report changed")

                recheck_inputs(meter)
                guard()
                report["pins_before_preparation"] = pins(code_pins, meter)
                observed = 0

                def observe(learner, metadata):
                    nonlocal observed
                    guard()
                    if metadata["prototype_rows"] != 220:
                        return dict(probe_checkpoint=False)
                    if observed or (metadata["tick"], metadata["completed_updates"]) != (17, 7):
                        raise RuntimeError("single original220 checkpoint required")
                    observed += 1
                    state = nearest_probe.native_state(learner)
                    if (state.completed_updates, state.training_examples) != (7, 220):
                        raise RuntimeError("original source7/220 counters differ")
                    expected_features = [
                        row.observation for _, e in records for row in e.transitions
                    ]
                    expected_actions = [row.action for _, e in records for row in e.transitions]
                    if state.prototype_features.tolist() != [
                        list(row) for row in expected_features
                    ] or state.prototype_actions.tolist() != [
                        list(row) for row in expected_actions
                    ]:
                        raise RuntimeError("original220 append order/targets differ")
                    identity = nearest_probe.owner_identity(learner)
                    report["source_before"] = dict(
                        updates=state.completed_updates,
                        rows=state.training_examples,
                        numeric_bytes=state.prototype_features.nbytes
                        + state.prototype_actions.nbytes,
                    )
                    report["pins_before_probe"] = pins(code_pins, meter)
                    result = run_continuous_probe(
                        learner,
                        plan,
                        training_readouts=(by_name["a"], b22, by_name["train20"]),
                        check_boundary=guard,
                    )
                    report["probe"] = result
                    paid.append(("probe", result, encoded(result)))
                    guard()
                    nearest_probe.native_state(learner, state)
                    if any(
                        a is not b
                        for a, b in zip(
                            nearest_probe.owner_identity(learner), identity, strict=True
                        )
                    ):
                        raise RuntimeError("original source owner/arrays replaced after probe")
                    if not result["complete"]:
                        raise RuntimeError("reserved probe incomplete")
                    report["source_unchanged"] = True
                    return dict(
                        probe_checkpoint=True, complete=True, source_updates=7, source_rows=220
                    )

                prepared = sequence.run_sequence(
                    records[0][1],
                    tuple(e for _, e in records[1:]),
                    observer=observe,
                    fixed_input=True,
                    maximum_releases=6,
                )
                report["preparation"] = prepared
                paid.append(("preparation", prepared, encoded(prepared)))
                if not prepared["complete"] or observed != 1:
                    raise RuntimeError("original memory source preparation/probe incomplete")
                if (
                    meter.counts["appends"],
                    meter.counts["append_returns"],
                    meter.counts["append_rows"],
                ) != (8, 8, 238):
                    raise RuntimeError("declared7prep+1probe appends differ")
                recheck_inputs(meter)
                guard()
                report["pins_after"] = pins(code_pins, meter)
                report["native_endpoint"] = (
                    "unmeasured: current reserved frozen port excludes nearest"
                )
                report["complete"] = True
            except Exception as error:
                report["error"] = f"{type(error).__name__}: {error}"
            finally:
                setattr(Path, "open", original_open)
                memory.sample()
                report.update(
                    work=meter.counts,
                    file_opens=meter.file_opens,
                    permanent_stop=meter.stopped,
                    seconds=time.monotonic() - started,
                    peak_bytes=memory.peak_bytes,
                )
                report["unreturned_append_possible"] = (
                    meter.counts["appends"] != meter.counts["append_returns"]
                )
                report["budget_ok"] = (
                    report["seconds"] <= 45
                    and 0 < (memory.peak_bytes or 0) <= 1024**3
                    and meter.stopped is None
                )
                if not report["budget_ok"]:
                    report["complete"] = False
                payload = encoded(report)
                if len(payload.encode()) > 512 * 1024:
                    raise RuntimeError("capture exceeds512KiB; incomplete/spent")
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
