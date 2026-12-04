"""One original recurring current-only case; bounded work, cleanup and capture."""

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
os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
with (STAGE / "native.SPENT").open("x"):
    pass
STARTED = time.monotonic()


class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "torch":
            raise AssertionError("Torch is outside this conventional affine case")
        return None


sys.meta_path.insert(0, NoTorch())
from src.shared.process_memory import ProcessRssSampler

LIMITS = dict(
    owners=32,
    copies=50000,
    validations=100000,
    updates=10,
    update_rows=252,
    update_returns=10,
    fits=10,
    fit_rows=252,
    fit_returns=10,
    lstsq=10,
    lstsq_rows=252,
    predicts=112,
    predict_rows=496,
    core_predicts=112,
    core_rows=496,
    metrics=48,
    metric_rows=432,
    projections=100000,
    teachers=32,
    constructions=6,
    resets=6,
    steps=82,
    step_returns=82,
    gym_seeding=6,
    closes=12,
    close_returns=12,
    bundle_reads=1,
)


class Meter:
    def __init__(self):
        self.counts = dict.fromkeys(LIMITS, 0)
        self.stopped = None
        self.memory = None
        self.owners = []
        self.closed = set()
        self.cleanup_errors = []

    def check(self):
        peak = self.memory.peak_bytes
        if self.stopped is None:
            if time.monotonic() - STARTED >= 280:
                self.stopped = "280-second work deadline"
            elif peak is None or peak > 480 * 1024**2:
                self.stopped = "work RSS unavailable/exceeds480MiB"
        if self.stopped is not None:
            raise RuntimeError(self.stopped)

    def charge(self, key, amount=1, *, cleanup=False):
        if not cleanup:
            self.check()
        self.counts[key] += amount
        if self.counts[key] > LIMITS[key]:
            self.stopped = self.stopped or f"permanent cap exceeded: {key}"
            raise RuntimeError(self.stopped)


def wrap(meter, owner, name, key, *, rows=None, returned=None):
    original = getattr(owner, name)

    def operation(*args, **kwargs):
        meter.charge(key)
        if rows is not None:
            row_key, index = rows
            meter.charge(row_key, len(args[index]))
        result = original(*args, **kwargs)
        if returned is not None:
            meter.charge(returned)
        meter.check()
        return result

    setattr(owner, name, operation)


def bind(meter):
    import numpy as np
    from src.adapters import minigrid_context_linear_learner as port
    from src.core import categorical_linear_fit as linear
    from src.core import categorical_probability_scores as scores
    from src.core import minigrid_key_door as rules
    from src.infra import minigrid_key_door as native
    from src.infra.minigrid_memory import _MiniGridEpisode
    from scripts import run_minigrid_linear_fit_control as cli
    import gymnasium.utils.seeding as seeding

    wrap(meter, port.ContextLinearLearner, "__init__", "owners")
    wrap(meter, port, "copy_context_linear_training_snapshot", "copies")
    wrap(meter, linear.CategoricalLinearFit, "__post_init__", "validations")
    wrap(
        meter,
        port.ContextLinearLearner,
        "train_batch",
        "updates",
        rows=("update_rows", 1),
        returned="update_returns",
    )
    wrap(
        meter, port, "fit_categorical_linear", "fits", rows=("fit_rows", 0), returned="fit_returns"
    )
    wrap(meter, np.linalg, "lstsq", "lstsq", rows=("lstsq_rows", 0))
    wrap(meter, port.ContextLinearLearner, "predict", "predicts", rows=("predict_rows", 1))
    wrap(meter, port, "predict_categorical_linear", "core_predicts", rows=("core_rows", 1))
    wrap(meter, scores, "probability_scores", "metrics", rows=("metric_rows", 1))
    # Original functions re-enter their module globals, so these wrap nested
    # canonical validation as well as each caller's directly bound projection.
    for module_name, name in (
        ("src.core.minigrid_context_encoding", "context_public_history"),
        ("src.core.minigrid_context_encoding", "canonicalize_public_history"),
        ("src.core.minigrid_invariant_encoding", "canonicalize_public_history"),
        ("src.adapters.minigrid_train_catalogue", "context_public_history"),
        ("src.adapters.minigrid_train_catalogue", "canonicalize_public_history"),
        ("src.adapters.minigrid_context_linear_learner", "context_public_history"),
    ):
        module = __import__(module_name, fromlist=[name])
        wrap(meter, module, name, "projections")
    wrap(meter, rules.CueKeyDoorTeacher, "choose_action", "teachers")
    wrap(meter, native.MiniGridKeyDoor, "__init__", "constructions")
    wrap(meter, seeding, "np_random", "gym_seeding")
    wrap(meter, cli, "read_training_sources", "bundle_reads")
    initialize, close, step = (
        _MiniGridEpisode.__init__,
        _MiniGridEpisode.close,
        _MiniGridEpisode.step,
    )

    def start(owner, *args, **kwargs):
        meter.charge("resets")
        meter.owners.append(owner)  # Retain partial owners before backend work.
        return initialize(owner, *args, **kwargs)

    def finish(owner):
        meter.charge("closes", cleanup=True)
        value = close(owner)
        meter.charge("close_returns", cleanup=True)
        meter.closed.add(id(owner))
        return value

    def advance(owner, *args, **kwargs):
        meter.charge("steps")
        value = step(owner, *args, **kwargs)
        meter.charge("step_returns")
        return value

    _MiniGridEpisode.__init__, _MiniGridEpisode.close, _MiniGridEpisode.step = (
        start,
        finish,
        advance,
    )
    return finish


def main():
    meter = Meter()
    report, error, cleanup = None, None, None
    with ProcessRssSampler(interval_seconds=0.02) as memory:
        meter.memory = memory
        try:
            import importlib.metadata
            import numpy as np

            for package, expected in (
                ("numpy", "2.4.6"),
                ("minigrid", "3.1.0"),
                ("gymnasium", "1.2.3"),
            ):
                if importlib.metadata.version(package) != expected:
                    raise RuntimeError(f"frozen native environment differs: {package}")
            pins = json.loads((STAGE / "PINNED.json").read_text())
            for path, digest in pins.items():
                if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
                    raise RuntimeError(f"frozen source changed: {path}")
            cleanup = bind(meter)
            from scripts.minigrid_affine_workflow import run_workflow

            before_numpy, before_python = np.random.get_state(), random.getstate()
            report = run_workflow(recurring_training=True, recurring_current_only=True)
            after = np.random.get_state()
            numpy_same = (
                before_numpy[0] == after[0]
                and np.array_equal(before_numpy[1], after[1])
                and before_numpy[2:] == after[2:]
            )
            python_same = before_python == random.getstate()
            report["observer_rng"] = dict(numpy=numpy_same, python=python_same)
            if not numpy_same or not python_same:
                raise RuntimeError("caller RNG changed")
            meter.check()
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"
        finally:
            if cleanup is not None:
                for owner in meter.owners:
                    if id(owner) not in meter.closed:
                        try:
                            cleanup(owner)
                        except Exception as failure:
                            meter.cleanup_errors.append(f"{type(failure).__name__}: {failure}")
            memory.sample()
            record = dict(
                status="complete"
                if error is None and report is not None and report.get("status") == "complete"
                else "failed_spent",
                error=error,
                seconds=time.monotonic() - STARTED,
                peak_rss_bytes=memory.peak_bytes,
                counts=meter.counts,
                limits=LIMITS,
                permanent_stop=meter.stopped,
                owner_count=len(meter.owners),
                closed_owners=len(meter.closed),
                cleanup_errors=meter.cleanup_errors,
                runtime=dict(python=sys.version, threads=2),
            )
            record["hard_budget_ok"] = (
                record["seconds"] <= 300 and 0 < (memory.peak_bytes or 0) <= 512 * 1024**2
            )
            if (
                not record["hard_budget_ok"]
                or meter.cleanup_errors
                or len(meter.closed) != len(meter.owners)
            ):
                record["status"] = "failed_spent"
            if report is not None:
                payload = (json.dumps(report, allow_nan=False) + "\n").encode("utf-8")
                if len(payload) <= 4 * 1024**2:
                    record["actual_bytes"] = len(payload)
                    record["actual_sha256"] = hashlib.sha256(payload).hexdigest()
                    with (STAGE / "actual.json").open("xb") as output:
                        output.write(payload)
                else:
                    record["status"], record["error"] = "failed_spent", "actual report exceeds4MiB"
            memory.sample()
            record["seconds"] = time.monotonic() - STARTED
            record["peak_rss_bytes"] = memory.peak_bytes
            record["hard_budget_ok"] = (
                record["seconds"] <= 300 and 0 < (memory.peak_bytes or 0) <= 512 * 1024**2
            )
            if not record["hard_budget_ok"]:
                record["status"] = "failed_spent"
            with (STAGE / "native-observations.json").open("x") as output:
                json.dump(record, output, indent=2)
            print(json.dumps(record), flush=True)
    return 0 if record["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
