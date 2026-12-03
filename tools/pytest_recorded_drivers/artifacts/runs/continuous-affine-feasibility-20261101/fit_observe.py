"""Single same-data cold affine fit; count work without executing old policies."""

import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import random
import sys
import time

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[2]
sys.path.insert(0, str(ROOT))
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
with (STAGE / "case.SPENT").open("x"):
    pass
STARTED = time.monotonic()


class NoRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in (
            "torch",
            "gymnasium",
            "mani_skill",
            "sapien",
            "minigrid",
            "pygame",
        ):
            raise AssertionError("runtime outside TRAIN-only affine allowance: " + fullname)
        return None


sys.meta_path.insert(0, NoRuntime())
from src.shared.process_memory import ProcessRssSampler

LIMITS = dict(
    fits=1,
    fit_rows=198,
    fit_returns=1,
    solves=1,
    solve_rows=198,
    solve_returns=1,
    predicts=1,
    predict_rows=198,
    predict_returns=1,
    matmuls=1,
    metrics=7,
    metric_rows=396,
    models=2,
    array_copies=64,
    array_values=100000,
    main_opens=2,
    correction_opens=3,
    forbidden=0,
)


class Meter:
    def __init__(self):
        self.counts = dict.fromkeys(LIMITS, 0)
        self.stopped = None
        self.memory = None

    def check(self):
        if self.stopped is None:
            if time.monotonic() - STARTED >= 75:
                self.stopped = "75-second workstop"
            elif self.memory.peak_bytes is None or self.memory.peak_bytes > 480 * 1024**2:
                self.stopped = "work RSS unavailable/exceeds480MiB"
        if self.stopped is not None:
            raise RuntimeError(self.stopped)

    def charge(self, key, amount=1):
        self.check()
        self.counts[key] += amount
        if self.counts[key] > LIMITS[key]:
            self.stopped = f"permanent work cap: {key}"
            raise RuntimeError(self.stopped)


def wrap(meter, owner, name, key, *, rows=None, returned=None):
    original = getattr(owner, name)

    def call(*args, **kwargs):
        meter.charge(key)
        if rows is not None:
            counter, index = rows
            meter.charge(counter, len(args[index]))
        result = original(*args, **kwargs)
        if returned is not None:
            meter.charge(returned)
        meter.check()
        return result

    setattr(owner, name, call)


def bind(meter):
    import numpy as np
    from scripts import fit_aggregated_affine_control as app
    from src.core import continuous_affine_fit as core
    from src.core import continuous_bc as bc
    from src.adapters.numpy_continuous_bc import NumpyContinuousBCLearner
    from src.adapters.numpy_continuous_pc import NumpyContinuousPCLearner

    wrap(meter, app, "fit_continuous_affine", "fits", rows=("fit_rows", 0), returned="fit_returns")
    wrap(meter, np.linalg, "lstsq", "solves", rows=("solve_rows", 0), returned="solve_returns")
    wrap(
        meter,
        app,
        "predict_continuous_affine",
        "predicts",
        rows=("predict_rows", 1),
        returned="predict_returns",
    )
    wrap(meter, np, "matmul", "matmuls")
    wrap(meter, app, "_metrics", "metrics", rows=("metric_rows", 0))
    wrap(meter, core.ContinuousAffineFit, "__post_init__", "models")
    for module in (core, bc):
        original = module._array

        def copied(value, *args, operation=original, **kwargs):
            meter.charge("array_copies")
            meter.charge("array_values", value.size)
            return operation(value, *args, **kwargs)

        module._array = copied
    for kind in (NumpyContinuousBCLearner, NumpyContinuousPCLearner):
        for name in ("__init__", "train_batch", "restore_state"):
            wrap(meter, kind, name, "forbidden")
    return app


def main():
    meter = Meter()
    report, error, raw, rng, io_bytes = None, None, None, None, None
    with ProcessRssSampler(interval_seconds=0.02) as memory:
        meter.memory = memory
        try:
            import numpy as np

            if np.__version__ != "2.4.6":
                raise RuntimeError("frozen NumPy environment differs")
            pins = json.loads((STAGE / "PINNED.json").read_text())
            for path, digest in pins.items():
                if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
                    raise RuntimeError("frozen source changed: " + path)
            app = bind(meter)
            source_files = {
                os.path.normcase(os.path.abspath(app.SOURCE)): "main_opens",
                os.path.normcase(
                    os.path.abspath(
                        ROOT / "artifacts/runs/push-on-policy-corrections-20261021/run.json"
                    )
                ): "correction_opens",
            }
            old_root = os.path.normcase(str(ROOT / "artifacts/runs")) + os.sep
            own_root = os.path.normcase(str(STAGE)) + os.sep

            def audit(event, args):
                if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
                    return
                path = os.path.normcase(os.path.abspath(os.fsdecode(args[0])))
                mode = args[1]
                reading = mode is None or "r" in mode
                if reading and path in source_files:
                    meter.charge(source_files[path])
                elif (
                    reading
                    and path.startswith(old_root)
                    and not path.startswith(own_root)
                    and path.endswith(".json")
                ):
                    meter.charge("forbidden")

            sys.addaudithook(audit)
            before_numpy, before_python = np.random.get_state(), random.getstate()
            report = app.run_control(STAGE / "actual.json")
            after = np.random.get_state()
            rng = dict(
                numpy=(
                    before_numpy[0] == after[0]
                    and np.array_equal(before_numpy[1], after[1])
                    and before_numpy[2:] == after[2:]
                ),
                python=before_python == random.getstate(),
            )
            if not all(rng.values()):
                raise RuntimeError("caller RNG changed")
            if report.get("complete"):
                sources = report["sources"]
                io_bytes = (
                    sources["accepted_study_read_work"]["bytes"]
                    + 2 * sources["original_correction"]["bytes"]
                    + report["original_correction_final_read"]["bytes"]
                )
                if io_bytes > 16 * 1024**2:
                    raise RuntimeError("source returned-byte allowance exceeded")
                expected = dict(
                    fits=1,
                    fit_rows=198,
                    fit_returns=1,
                    solves=1,
                    solve_rows=198,
                    solve_returns=1,
                    predicts=1,
                    predict_rows=198,
                    predict_returns=1,
                    matmuls=1,
                    metrics=7,
                    metric_rows=396,
                    models=2,
                    main_opens=2,
                    correction_opens=3,
                    forbidden=0,
                )
                if any(meter.counts[k] != v for k, v in expected.items()):
                    raise RuntimeError("completed fit lacks its exact observed work prefix")
            raw = (STAGE / "actual.json").read_bytes()  # Producer's sole output read.
            if len(raw) > 1024**2:
                raise RuntimeError("actual report exceeds1MiB")
            meter.check()
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"
        finally:
            memory.sample()
            record = dict(
                status="complete"
                if error is None and report is not None and report.get("complete")
                else "failed_spent",
                error=error,
                seconds=time.monotonic() - STARTED,
                peak_bytes=memory.peak_bytes,
                counts=meter.counts,
                limits=LIMITS,
                permanent_stop=meter.stopped,
                unknown_work=error is not None or report is None or not report.get("complete"),
                scope="one cold physical affine fit; no neural model/optimizer/RNG/teacher/robot/probe/final; selected arrays only, not FLOPs/all copies",
            )
            if report is not None and report.get("complete"):
                record.update(rng=rng, source_io_bytes=io_bytes)
            if raw is not None:
                record.update(actual_bytes=len(raw), actual_sha256=hashlib.sha256(raw).hexdigest())
            record["hard_budget_ok"] = (
                record["seconds"] <= 90 and 0 < (memory.peak_bytes or 0) <= 512 * 1024**2
            )
            if not record["hard_budget_ok"]:
                record["status"] = "failed_spent"
            with (STAGE / "observations.json").open("x") as handle:
                json.dump(record, handle, indent=2)
            print(json.dumps(record), flush=True)
    return 0 if record["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
