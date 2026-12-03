"""One fixed #365 joint-only genuine published workflow; original authorities, no retry."""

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
from types import SimpleNamespace
from typing import Any

from case_checks import (
    ARMS,
    validate_arm,
    pin_saved_reports,
    require_saved,
)

ROOT = Path.cwd().resolve()
STAGE = ROOT / "artifacts/runs/shared-linear-published-native-20261031"
ARGS = [
    "--method",
    "linear_fit",
    "--context-return",
    "--train-update",
    "minimum_change",
    "--replay",
    "coverage",
    "--replay-joint",
    "joint",
    "--shared-serving",
    "--output",
] + [str(STAGE / "joint.json")]

SOURCES = (
    "scripts/recurring_ticket_workflow_example.py",
    "scripts/ticket_workflow_linear.py",
    "scripts/ticket_workflow_rehearsal.py",
    "scripts/ticket_controller_streams.py",
    "scripts/run_ticket_workflow.py",
    "src/adapters/linear_fit_learner.py",
    "src/adapters/linear_fit_decision.py",
    "src/core/categorical_linear_fit.py",
    "src/core/categorical_linear_state.py",
    "src/core/shared_linear_replay.py",
    "src/core/context_joint_replay.py",
    "src/core/demonstration_episode.py",
    "src/core/demonstration_schedule_witness.py",
    "src/core/coverage_replay.py",
    "src/core/shared_replay_schedule.py",
    "src/core/replay_retention.py",
    "src/core/experience.py",
    "src/core/actor_ports.py",
    "src/core/learner_ports.py",
    "src/core/decision_features.py",
    "src/core/ticket_workflow.py",
    "src/core/temporal_decision_sequence.py",
    "src/app/coupled_attribution.py",
    "src/app/stream_rehearsal.py",
    "src/app/context_joint_rehearsal.py",
    "src/app/toy_execution_budget.py",
    "src/app/actor_shadow.py",
    "src/app/ticket_workflow.py",
    "scripts/shared_linear_publication.py",
    "scripts/context_head_serving.py",
    "src/adapters/linear_fit_serving.py",
    "src/adapters/context_serving.py",
    "src/core/typed_decision.py",
    "src/core/promotion_guard.py",
    "src/core/resource_sharing.py",
    "src/core/serving_ports.py",
    "src/app/serving_promotion.py",
    "src/app/promotion_guard_evaluation.py",
    "src/app/resource_sharing.py",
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
    """One source-only, metadata-only check; no project or numerical imports."""
    started = time.monotonic()
    assert str(ROOT).startswith("/mnt/d/") and sys.version_info[:2] == (3, 12)
    assert importlib.metadata.version("numpy") == "1.26.4"
    assert not (STAGE / "native.attempted").exists()
    assert len(SOURCES) == len(set(SOURCES)) == 39
    for name in (
        *SOURCES,
        *(str(STAGE / n) for n in ("producer.py", "analysis.py", "case_checks.py")),
    ):
        ast.parse(Path(name).read_text(encoding="utf-8-sig"))
    assert literal("scripts/run_ticket_workflow.py", "CONTEXT_TASKS") == (
        ("v1", "invoice"),
        ("v1", "password"),
        ("v2", "invoice"),
        ("v2", "parcel"),
    )
    assert literal("scripts/recurring_ticket_workflow_example.py", "CHECKPOINTS") == (0, 4, 8, 12)
    assert not any(n.split(".")[0] in ("numpy", "torch", "src", "scripts") for n in sys.modules)
    peak = importlib.import_module("resource").getrusage(0).ru_maxrss * 1024
    result = dict(
        complete=True,
        seconds=time.monotonic() - started,
        peak_bytes=peak,
        argv=ARGS,
        python=sys.version,
        numpy_metadata="1.26.4",
        project_numeric_imports=False,
        sources=list(SOURCES),
        source_sha256={n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in SOURCES},
        driver_sha256={
            n: hashlib.sha256((STAGE / n).read_bytes()).hexdigest()
            for n in ("producer.py", "analysis.py", "case_checks.py")
        },
        arms=list(ARMS),
        expected_fit_calls=16,
        expected_fit_rows=120,
    )
    assert result["seconds"] <= 30 and peak <= 128 * 1024**2
    with (STAGE / "preflight.json").open("x") as out:
        json.dump(result, out, indent=2)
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
    "solves": 16,
    "solve_rows": 120,
    "cold_core": 1,
    "cold_rows": 6,
    "minimum_core": 15,
    "minimum_rows": 114,
    "minimum_ports": 16,
    "minimum_port_rows": 120,
    "cold_ports": 0,
    "scheduled_training_products": 46,
    "scheduled_training_rows": 348,
    "probability": 2,
    "probability_rows": 12,
    "typed_affine": 240,
    "typed_affine_rows": 240,
    "predict_ports": 4,
    "predict_rows": 24,
    "typed": 240,
    "episodes": 40,
    "dispatch": 336,
    "teachers": 2,
    "teacher_traces": 8,
    "trajectory_teachers": 24,
    "context_init": 0,
    "generic_init": 256,
    "context_restore": 0,
    "generic_restore": 512,
    "context_fork": 0,
    "generic_fork": 128,
    "random": 0,
    "pickle_calls": 500000,
    "pickle_bytes": 1024 * 1024**2,
    "minimum_design": 15,
    "guard_measurements": 4,
    "guard_measurement_rows": 24,
}
counts = dict.fromkeys(caps, 0)
returned = dict.fromkeys(caps, 0)
blocked = []
captured: dict[str, Any] = {}
arm_records: list[dict] = []
information: dict[str, Any] = {}
information_bytes = 0
saved_pins: dict[str, tuple] = {}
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
            # This port receives a GuardBatch, not its array; count its rows
            # before delegation so a lost return remains permanently charged.
            batch = args[rows[1]]
            charge[rows[0]] = len(batch.features if key == "guard_measurements" else batch)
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
        saved_evidence_pins=saved_pins,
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

        import src.core.categorical_linear_fit as core
        import src.app.ticket_workflow as workflow
        import src.core.ticket_workflow as domain
        import scripts.run_ticket_workflow as teachers
        import scripts.ticket_workflow_rehearsal as rehearsal
        import scripts.shared_linear_publication as publication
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
                    bounded._observed_365 = True
                setattr(cls, name, bounded)

            def initializer(original, prefix):
                bounded = observe(original, prefix + "_init")

                @wraps(original)
                def initialize(self, *args, **kwargs):
                    bounded(self, *args, **kwargs)
                    owner = type(self)
                    fork = owner.__dict__.get("fork")
                    if fork is not None and not getattr(fork, "_observed_365", False):
                        counted = observe(fork, prefix + "_fork")
                        counted._observed_365 = True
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
            if snapshot_work["calls"] > 100000:
                raise CapReached("snapshot API call allowance spent")
            state = original_snapshot(self)
            if state.model is not None:
                snapshot_work["coefficient_values"] += sum(len(r) for r in state.model.coefficients)
            if snapshot_work["coefficient_values"] > 6000000:
                raise CapReached("snapshot API coefficient allowance spent")
            return state

        setattr(LinearFitLearner, "snapshot_state", snapshot)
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

        from dataclasses import asdict
        import pickle
        import src.app.context_joint_rehearsal as preparation
        from src.app.coupled_attribution import AttributionStream

        raw_pickle = pickle.dumps

        def pickle_work(*args, **kwargs):
            counts["pickle_calls"] += 1
            if counts["pickle_calls"] > caps["pickle_calls"]:
                raise CapReached("pickle call cap")
            value = raw_pickle(*args, **kwargs)
            counts["pickle_bytes"] += len(value)
            returned["pickle_calls"] += 1
            returned["pickle_bytes"] += len(value)
            if counts["pickle_bytes"] > caps["pickle_bytes"]:
                raise CapReached("pickle output byte-visits cap")
            return value

        pickle.dumps = pickle_work

        raw_prepare = preparation.prepare_shared_rehearsal

        def prepared(policy, schema, selection, current, maximum_rows, wake_role):
            result = raw_prepare(policy, schema, selection, current, maximum_rows, wake_role)
            selected, packet, detail = result

            # Content matching only; no task outcome chooses a packet or recipe.
            batch = SimpleNamespace()
            batch.features, batch.targets = current
            batch.role = wake_role
            batch.context = "current"
            batch.row_ids = ()
            batch.num_classes = 6
            information.setdefault("replay_packets", []).append(
                dict(current=batch_information(batch), selected_ids=list(selected.sample_ids))
            )
            return result

        replace_aliases(raw_prepare, prepared)

        def authority(session):
            return (
                id(session),
                id(session.budget),
                asdict(session.budget),
                id(session.clock),
                session.started_at,
                id(session.process_rss_sampler),
                id(session.progress),
            )

        raw_init = AttributionStream.__init__

        def initialize(self, learner, training, heldout, *args, **kwargs):
            assert (
                heldout == ()
                and kwargs["training_only"] is True
                and kwargs["replay_consent"] is True
            )
            information["training"] = [batch_information(b) for b in training]
            information["initial"] = asdict(learner.snapshot_state())
            helper = kwargs["rehearsal"]
            wake = kwargs["budget"]
            replay = helper._replay_budget
            information["birth_consent"] = kwargs["replay_consent"] is True
            captured["live"] = (
                self,
                learner,
                authority(wake),
                authority(replay),
                learner.snapshot_state(),
            )
            return raw_init(self, learner, training, heldout, *args, **kwargs)

        setattr(AttributionStream, "__init__", initialize)

        raw_publication_init = publication.SharedLinearPublication.__init__

        def publication_init(self, learner, spec, budget, batches):
            raw_publication_init(self, learner, spec, budget, batches)
            captured["publication"] = (
                self,
                id(self.actor),
                id(self.gate),
                id(budget),
                self.actor.serving_snapshot(),
            )
            information["guards"] = [
                batch_information(
                    SimpleNamespace(
                        features=b.features,
                        targets=b.targets,
                        role=b.role,
                        context=b.task_id,
                        row_ids=b.sample_keys,
                        num_classes=6,
                    )
                )
                for b in self.guards
            ]

        setattr(publication.SharedLinearPublication, "__init__", publication_init)
        setattr(
            publication.SharedLinearPublication,
            "_guard_measure",
            observe(
                publication.SharedLinearPublication._guard_measure,
                "guard_measurements",
                ("guard_measurement_rows", 2),
            ),
        )

        original_run = entry.run_example

        def capture(**kwargs):
            report = original_run(**kwargs)
            captured["report"] = report
            return report

        entry.run_example = capture

        def run_arm(control):
            global ARGS, information, current_control
            require_saved(STAGE, saved_pins)
            current_control = control
            information = {}
            captured.clear()
            ARGS = [
                "--method",
                "linear_fit",
                "--context-return",
                "--train-update",
                "minimum_change",
                "--replay",
                "coverage",
                "--replay-joint",
            ] + [control, "--shared-serving", "--output", str(STAGE / (control + ".json"))]
            before, before_return = dict(counts), dict(returned)
            begin = time.monotonic()
            cli_exit = entry.main(ARGS)
            report = captured["report"]
            live, learner, wake_pin, replay_pin, initial = captured["live"]
            wake = live._budget
            replay = live._rehearsal._replay_budget
            information["authority_unchanged"] = (
                authority(wake) == wake_pin and authority(replay) == replay_pin
            )
            information["source_actor_unchanged"] = (
                learner.snapshot_state() == initial == live._runtime.actor.snapshot_state().state
            )
            session, actor_id, gate_id, budget_id, initial_slot = captured["publication"]
            final_slot = session.actor.serving_snapshot()
            information["publication_owners_unchanged"] = (
                actor_id == id(session.actor)
                and gate_id == id(session.gate)
                and budget_id == id(session.budget) == id(wake)
                and session.budget is session._budget_owner
            )
            information["original_slot_restored"] = (
                final_slot.actor_version == initial_slot.actor_version
                and final_slot.model_state == initial_slot.model_state
                and final_slot.configuration == initial_slot.configuration
                and final_slot.metadata == initial_slot.metadata
                and final_slot.cache == initial_slot.cache
                and final_slot.last_cache_tick == initial_slot.last_cache_tick
            )
            information["generations"] = [initial_slot.generation, final_slot.generation]
            information["actor_versions"] = [initial_slot.actor_version, final_slot.actor_version]
            information["live_shared_row_matches"] = (
                session.preserved_work() == report["shared_serving"]
            )
            experiences = live._runtime._inbox._experiences
            information["all_experiences_reusable"] = len(experiences) == 12 and all(
                e.permissions.training is True and e.permissions.replay is True
                for e in experiences.values()
            )
            information["clocks"] = [
                dict(
                    started_at=b.started_at,
                    last_clock=b.last_clock,
                    updates=b.updates_completed,
                    replay_rows=b.replay_examples_completed,
                )
                for b in (wake, replay)
            ]
            raw = json.dumps(report, default=entry._encode_report, allow_nan=False).encode()
            assert len(raw) <= 16 * 1024**2
            compressed = gzip.compress(raw, mtime=0)
            assert stage_bytes() + len(compressed) + 65536 <= 16 * 1024**2
            (STAGE / (control + "-raw.json.gz")).open("xb").write(compressed)
            saved_pins.update(pin_saved_reports(STAGE, control, json.loads(raw)))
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
            report, item = result
            require_sources()
            require_saved(STAGE, saved_pins)
            assert item["cli_exit"] == 0, report.get("error")
            validate_arm(report, item["counts"], item["returned"], control, item["information"])
            item["validated"] = True

        admit_next(run_arm("joint"), "joint")
        assert not blocked and counts["solves"] == returned["solves"] == 16
        status = 0
    except BaseException as caught:
        error = f"{type(caught).__name__}: {caught}"
        if "report" in captured and current_control is not None:
            path = STAGE / (current_control + "-partial.json.gz")
            if not path.exists():
                raw = json.dumps(captured["report"], default=str, allow_nan=False).encode()
                if len(raw) <= 16 * 1024**2:
                    compressed = gzip.compress(raw, mtime=0)
                    if stage_bytes() + len(compressed) + 65536 <= 16 * 1024**2:
                        path.open("xb").write(compressed)
    finally:
        finished.set()
result = work_receipt(sampler.peak_bytes or 0)
with (STAGE / "work.json").open("x", encoding="utf-8") as work_output:
    json.dump(result, work_output, indent=2)
(STAGE / "SPENT.txt").open("x").write(str(error or "sole case spent; no retry"))
assert stage_bytes() <= 16 * 1024**2
print(json.dumps(result))
raise SystemExit(status if result["budget_ok"] else 2)
