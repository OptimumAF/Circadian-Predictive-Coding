"""One fixed #360 two-arm shared-head comparison; original authorities, no retry."""

import ast
import gzip
import hashlib
import importlib.abc
import importlib.metadata
import importlib.util
import json
import os
import random
from pathlib import Path
import sys
import threading
import time
from functools import wraps

from case_checks import ARMS, validate_arm, source_signature, require_matched, run_controls

ROOT = Path.cwd().resolve()
STAGE = ROOT / "artifacts/runs/shared-linear-once-comparison-20261031"
ARGS = [
    "--method",
    "linear_fit",
    "--context-return",
    "--reserved-probe",
    "--probe-update",
    "minimum_change",
    "--train-update",
    "minimum_change",
    "--probe-rehearsal",
    "current_only",
    "--probe-return-once",
    "--output",
    str(STAGE / "current_only.json"),
]

SOURCES = (
    "scripts/recurring_ticket_workflow_example.py",
    "scripts/ticket_workflow_linear.py",
    "scripts/ticket_controller_streams.py",
    "scripts/run_ticket_workflow.py",
    "scripts/ticket_native_probe.py",
    "scripts/ticket_linear_probe.py",
    "scripts/context_head_probe.py",
    "scripts/context_head_serving.py",
    "src/adapters/linear_fit_learner.py",
    "src/adapters/linear_fit_decision.py",
    "src/core/categorical_linear_fit.py",
    "src/core/categorical_linear_state.py",
    "src/app/coupled_attribution.py",
    "src/app/fresh_task_probe.py",
    "src/app/probe_return_phase.py",
    "src/app/ticket_workflow.py",
    "src/core/ticket_workflow.py",
    "src/core/temporal_decision_sequence.py",
    "src/core/decision_features.py",
    "src/app/reserved_probe_summary.py",
    "src/core/probe_task_outcomes.py",
    "scripts/context_catalog_learning.py",
    "src/app/toy_execution_budget.py",
    "src/core/shared_linear_replay.py",
    "scripts/ticket_linear_rehearsal.py",
)


def literal(path, name):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8-sig"))
    return ast.literal_eval(
        next(
            n.value
            for n in tree.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)
        )
    )


def require_sources():
    receipt = json.loads((STAGE / "preflight.json").read_text())
    assert receipt["complete"] is True and receipt["sources"] == list(SOURCES)
    assert set(receipt["source_sha256"]) == set(SOURCES)
    assert set(receipt["driver_sha256"]) == {"producer.py", "analysis.py", "case_checks.py"}
    for name, digest in receipt["source_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
    for name, digest in receipt["driver_sha256"].items():
        assert hashlib.sha256((STAGE / name).read_bytes()).hexdigest() == digest


def stage_bytes():
    return sum(
        p.stat().st_size
        for p in STAGE.rglob("*")
        if p.is_file() and not p.is_relative_to(STAGE / "cache")
    )


def preflight():
    """Read only source/metadata, never import project/numerical modules."""
    started = time.monotonic()
    for name in ("producer.py", "analysis.py", "case_checks.py"):
        ast.parse((STAGE / name).read_text(encoding="utf-8"))
    for name in ("scripts/ticket_native_probe.py", "scripts/recurring_ticket_workflow_example.py"):
        ast.parse((ROOT / name).read_text(encoding="utf-8"))
    assert str(ROOT).startswith("/mnt/d/") and sys.version_info[:2] == (3, 12)
    assert importlib.metadata.version("numpy") == "1.26.4"
    assert not (STAGE / "native.attempted").exists()
    assert len(SOURCES) == len(set(SOURCES)) == 25
    for name in SOURCES:
        source = ROOT / name
        assert source.resolve().is_relative_to(ROOT) and not source.is_symlink()
    old = literal("scripts/run_ticket_workflow.py", "CONTEXT_TASKS")
    fresh = literal("scripts/context_head_probe.py", "TRANSFER_TASKS")
    points = literal("scripts/recurring_ticket_workflow_example.py", "CHECKPOINTS")
    private_points = literal("scripts/ticket_native_probe.py", "CHECKPOINTS")
    phases = literal("src/app/reserved_probe_summary.py", "PHASES")
    assert old == (("v1", "invoice"), ("v1", "password"), ("v2", "invoice"), ("v2", "parcel"))
    assert fresh == (("v1", "parcel"), ("v2", "password"))
    assert points == (0, 4, 8, 12) and private_points == (0, 4, 8, 16)
    assert phases == ("before_probe", "after_probe", "after_return")
    assert len(literal("src/core/temporal_decision_sequence.py", "VOCABULARY")) == 4
    slots = [
        (p, s, v, c)
        for p in points
        for s in (("ordinary", "stale_once", "revoke_commit") if p == 12 else ("ordinary",))
        for v, c in old
    ]
    private_slots = [(p, "ordinary", v, c) for p in phases for v, c in (*old, *fresh)]
    assert len(slots) == 24 and len(private_slots) == 18
    assert not any(n.split(".")[0] in ("numpy", "torch", "src", "scripts") for n in sys.modules)
    spec = importlib.util.find_spec("numpy")
    memory_api = importlib.import_module("resource")
    peak = memory_api.getrusage(memory_api.RUSAGE_SELF).ru_maxrss * 1024
    assert peak <= 128 * 1024**2 and time.monotonic() - started <= 30
    result = dict(
        complete=True,
        seconds=time.monotonic() - started,
        argv=ARGS,
        python=sys.version,
        numpy_metadata="1.26.4",
        numpy_origin=None if spec is None else spec.origin,
        project_numeric_imports=False,
        peak_bytes=peak,
        sources=list(SOURCES),
        source_sha256={n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in SOURCES},
        driver_sha256={
            n: hashlib.sha256((STAGE / n).read_bytes()).hexdigest()
            for n in ("producer.py", "analysis.py", "case_checks.py")
        },
        arms=list(ARMS),
        source_slots=slots,
        private_slots=private_slots,
        private_points=private_points,
        expected_fit_calls=88,
        expected_fit_rows=1008,
        expected_direct_teacher_builders=8,
        expected_direct_teacher_traces=32,
    )
    with (STAGE / "preflight.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
    print(json.dumps(result))


if sys.argv[1:] == ["--preflight"]:
    preflight()
    raise SystemExit(0)
assert not sys.argv[1:]
assert str(ROOT).startswith("/mnt/d/")
(STAGE / "native.attempted").open("x").close()
started = time.monotonic()
require_sources()
sys.path.insert(0, str(ROOT))
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
from src.shared.process_memory import ProcessRssSampler

caps = {
    "solves": 88,
    "solve_rows": 1008,
    "cold_core": 2,
    "cold_rows": 12,
    "minimum_core": 86,
    "minimum_rows": 996,
    "minimum_ports": 88,
    "minimum_port_rows": 1008,
    "cold_ports": 0,
    "scheduled_training_products": 260,
    "scheduled_training_rows": 3000,
    "probability": 2048,
    "probability_rows": 16384,
    "typed_affine": 4096,
    "typed_affine_rows": 32768,
    "predict_ports": 1024,
    "predict_rows": 8192,
    "typed": 1024,
    "episodes": 84,
    "dispatch": 1024,
    "teachers": 8,
    "teacher_traces": 32,
    "trajectory_teachers": 0,
    "context_init": 0,
    "generic_init": 1024,
    "context_restore": 0,
    "generic_restore": 2048,
    "context_fork": 0,
    "generic_fork": 512,
    "random": 0,
    "minimum_design": 86,
}
counts = dict.fromkeys(caps, 0)
returned = dict.fromkeys(caps, 0)
blocked = []
captured = {}
arm_records: list[dict] = []
information = {}
information_bytes = 0
previous_signature = None
current_control = None
snapshot_work = dict(calls=0, coefficient_values=0)
status = 1
error = None
finished = threading.Event()


class CapReached(BaseException):
    pass


class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("torch", "torchvision", "gymnasium", "mani_skill", "sapien"):
            blocked.append(fullname)
            raise CapReached("Torch forbidden")


sys.meta_path.insert(0, BlockTorch())


def observe(original, key, rows=None, extra_products=0):
    @wraps(original)
    def call(*args, **kwargs):
        charge = {key: 1}
        if key == "teachers":
            charge["teacher_traces"] = 4
        if rows is not None:
            charge[rows[0]] = len(args[rows[1]])
        if extra_products:
            charge["scheduled_training_products"] = extra_products
            charge["scheduled_training_rows"] = extra_products * len(args[0])
        for name, value in charge.items():
            counts[name] += value
        if any(counts[k] > v for k, v in caps.items()):
            raise CapReached("original observation work allowance spent")
        result = original(*args, **kwargs)
        for name, value in charge.items():
            returned[name] += value
        return result

    return call


def replace_aliases(original, replacement):
    """Bind actual existing import aliases once, before any admitted work."""
    for module in tuple(sys.modules.values()):
        if not getattr(module, "__name__", "").startswith(("src.", "scripts.")):
            continue
        for name, value in tuple(vars(module).items()):
            if value is original:
                setattr(module, name, replacement)


def work_receipt(peak):
    elapsed = time.monotonic() - started
    return dict(
        exit=status,
        error=error,
        seconds=elapsed,
        peak_bytes=peak,
        counts=counts,
        returned=returned,
        blocked_imports=blocked,
        snapshot_api=snapshot_work,
        arms=arm_records,
        information_bytes=information_bytes,
        budget_ok=elapsed <= 90
        and peak <= 512 * 1024**2
        and not blocked
        and all(counts[k] <= v for k, v in caps.items()),
        argv=ARGS,
        scope="named attempts/returns and conservatively scheduled design products; not FLOPs/exact heap/matched compute",
    )


with ProcessRssSampler(interval_seconds=0.01) as sampler:

    def guard():
        while not finished.wait(0.02):
            if time.monotonic() - started > 90 or (sampler.peak_bytes or 0) > 512 * 1024**2:
                failed = work_receipt(sampler.peak_bytes or 0)
                failed.update(exit=2, error="outer time/RSS cap")
                with (STAGE / "work.json").open("x") as output:
                    json.dump(failed, output, indent=2)
                (STAGE / "SPENT.txt").write_text("outer time/RSS cap", encoding="utf-8")
                os._exit(2)

    threading.Thread(target=guard, daemon=True).start()
    try:
        import numpy as np

        assert np.__version__ == "1.26.4" and "torch" not in sys.modules
        from scripts import recurring_ticket_workflow_example as entry

        importlib.import_module("scripts.ticket_native_probe")
        import src.core.categorical_linear_fit as core
        import scripts.context_head_probe as cohorts_api
        import scripts.ticket_linear_rehearsal as joint_api
        import src.app.ticket_workflow as workflow
        import src.core.ticket_workflow as domain
        import scripts.run_ticket_workflow as teachers
        import scripts.ticket_workflow_rehearsal as rehearsal
        from src.adapters.context_linear_fit_learner import ContextLinearFitLearner
        from src.adapters.linear_fit_learner import LinearFitLearner
        from src.adapters.context_linear_fit_decision import ContextLinearFitDecisionPredictor
        from src.adapters.linear_fit_decision import LinearFitDecisionPredictor

        np.linalg.lstsq = observe(np.linalg.lstsq, "solves", ("solve_rows", 0))
        for original, key, rows, products in (
            (core.fit_categorical_linear, "cold_core", ("cold_rows", 0), 0),
            (core.update_categorical_linear, "minimum_core", ("minimum_rows", 1), 0),
            (core._solve_design, "scheduled_training_products", None, 0),
            (core._solve_minimum_change, "minimum_design", None, 2),
            (core._predict_design, "probability", ("probability_rows", 0), 0),
            (core.predict_categorical_linear_logits, "typed_affine", ("typed_affine_rows", 1), 0),
            (workflow.run_workflow_episode, "episodes", None, 0),
            (domain.dispatch_workflow, "dispatch", None, 0),
            (teachers.training_cases, "teachers", None, 0),
            (rehearsal._ticket_trace, "trajectory_teachers", None, 0),
        ):
            if key == "scheduled_training_products":
                replacement = observe(original, key, ("scheduled_training_rows", 0))
            elif key == "minimum_design":
                # This entry charges only its two outer products; nested design
                # charges its own one product. No fourth duplicate charge.
                replacement = observe(original, key, extra_products=products)
            else:
                replacement = observe(original, key, rows)
            replace_aliases(original, replacement)
        for cls, prefix in ((ContextLinearFitLearner, "context"), (LinearFitLearner, "generic")):
            for name, suffix in (("restore_state", "restore"), ("fork", "fork")):
                bounded = observe(getattr(cls, name), prefix + "_" + suffix)
                if suffix == "fork":
                    bounded._observed_358 = True
                setattr(cls, name, bounded)

            def initializer(original, prefix):
                bounded = observe(original, prefix + "_init")

                @wraps(original)
                def initialize(self, *args, **kwargs):
                    bounded(self, *args, **kwargs)
                    owner = type(self)
                    fork = owner.__dict__.get("fork")
                    if fork is not None and not getattr(fork, "_observed_358", False):
                        counted = observe(fork, prefix + "_fork")
                        counted._observed_358 = True
                        owner.fork = counted

                return initialize

            setattr(cls, "__init__", initializer(cls.__init__, prefix))
            setattr(cls, "train_batch", observe(cls.train_batch, "cold_ports"))
            setattr(
                cls,
                "train_batch_minimum_change",
                observe(cls.train_batch_minimum_change, "minimum_ports", ("minimum_port_rows", 1)),
            )
            setattr(cls, "predict", observe(cls.predict, "predict_ports", ("predict_rows", 1)))
        original_snapshot = LinearFitLearner.snapshot_state

        def snapshot(self):
            snapshot_work["calls"] += 1
            if snapshot_work["calls"] > 50000:
                raise CapReached("snapshot API call allowance spent")
            state = original_snapshot(self)
            if state.model is not None:
                snapshot_work["coefficient_values"] += sum(len(r) for r in state.model.coefficients)
            if snapshot_work["coefficient_values"] > 3000000:
                raise CapReached("snapshot API coefficient allowance spent")
            return state

        LinearFitLearner.snapshot_state = snapshot
        for reader_type in (ContextLinearFitDecisionPredictor, LinearFitDecisionPredictor):
            setattr(reader_type, "__call__", observe(reader_type.__call__, "typed"))
        for name in ("normal", "uniform", "rand", "randn", "default_rng", "seed", "set_state"):
            setattr(np.random, name, observe(getattr(np.random, name), "random"))
        for name in ("random", "seed", "setstate"):
            setattr(random, name, observe(getattr(random, name), "random"))

        def batch_information(batch):
            global information_bytes
            x, y = batch.features.tobytes(), batch.targets.tobytes()
            information_bytes += len(x) + len(y)
            if information_bytes > 131072:
                raise CapReached("information byte-visits allowance spent")
            return dict(
                role=batch.role,
                context=batch.context,
                row_ids=batch.row_ids,
                num_classes=batch.num_classes,
                shape=batch.features.shape,
                target_shape=batch.targets.shape,
                dtype=str(batch.features.dtype),
                target_dtype=str(batch.targets.dtype),
                features_sha256=hashlib.sha256(x).hexdigest(),
                targets_sha256=hashlib.sha256(y).hexdigest(),
            )

        original_cohorts = cohorts_api.build_head_cohorts

        def cohort_information(*args, **kwargs):
            built = original_cohorts(*args, **kwargs)
            information["cohorts"] = [[batch_information(b) for b in group] for group in built]
            return built

        replace_aliases(original_cohorts, cohort_information)
        original_source_packets = joint_api.SourceTrainPackets.__init__

        def source_information(self, *args, **kwargs):
            original_source_packets(self, *args, **kwargs)
            information["source_train"] = [batch_information(b) for b in self._stream._training]
            information["bank"] = [batch_information(b) for b in self._bank]

        joint_api.SourceTrainPackets.__init__ = source_information

        original_run = entry.run_example

        def capture(**kwargs):
            report = original_run(**kwargs)
            captured["report"] = report
            return report

        entry.run_example = capture

        def run_arm(control):
            global ARGS, information, current_control
            current_control = control
            information = {}
            captured.clear()
            ARGS = [
                "--method",
                "linear_fit",
                "--context-return",
                "--reserved-probe",
                "--probe-update",
                "minimum_change",
                "--train-update",
                "minimum_change",
                "--probe-rehearsal",
                control,
                "--probe-return-once",
                "--output",
                str(STAGE / (control + ".json")),
            ]
            before, before_return = dict(counts), dict(returned)
            begin = time.monotonic()
            cli_exit = entry.main(ARGS)
            report = captured["report"]
            raw = json.dumps(report, default=entry._encode_report, allow_nan=False).encode()
            assert len(raw) <= 8 * 1024**2
            compressed = gzip.compress(raw, mtime=0)
            assert stage_bytes() + len(compressed) + 65536 <= 8 * 1024**2
            (STAGE / (control + "-raw.json.gz")).open("xb").write(compressed)
            delta = {k: counts[k] - before[k] for k in counts}
            ret = {k: returned[k] - before_return[k] for k in returned}
            item = dict(
                control=control,
                cli_exit=cli_exit,
                seconds=time.monotonic() - begin,
                counts=delta,
                returned=ret,
                information=information,
                validated=False,
            )
            arm_records.append(item)
            return report, item

        def admit_next(result, control):
            global previous_signature
            report, item = result
            require_sources()
            assert item["cli_exit"] == 0, report.get("error")
            validate_arm(report, item["counts"], item["returned"], control, item["information"])
            signature = source_signature(report, item["information"])
            if previous_signature is not None:
                require_matched(previous_signature, signature)
            previous_signature = signature
            item["validated"] = True

        run_controls(run_arm, admit_next)
        assert not blocked and counts["solves"] == returned["solves"] == 88
        status = 0
    except BaseException as caught:
        error = f"{type(caught).__name__}: {caught}"
        if "report" in captured and current_control is not None:
            path = STAGE / (current_control + "-partial.json.gz")
            if not path.exists():
                raw = json.dumps(captured["report"], default=str, allow_nan=False).encode()
                if len(raw) <= 8 * 1024**2:
                    compressed = gzip.compress(raw, mtime=0)
                    if stage_bytes() + len(compressed) + 65536 <= 8 * 1024**2:
                        path.open("xb").write(compressed)
    finally:
        finished.set()
result = work_receipt(sampler.peak_bytes or 0)
with (STAGE / "work.json").open("x", encoding="utf-8") as work_output:
    json.dump(result, work_output, indent=2)
(STAGE / "SPENT.txt").open("x").write(str(error or "sole case spent; no retry"))
assert stage_bytes() <= 8 * 1024**2
print(json.dumps(result))
raise SystemExit(status if result["budget_ok"] else 2)
