"""One genuine existing-command qualification; original authorities, no retry."""

import ast
import ctypes
import gzip
import hashlib
import importlib.abc
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import threading
import time
from functools import wraps
from typing import Any

from case_checks import validate_case, pin_saved, require_saved

ROOT = Path.cwd().resolve()
STAGE = Path(__file__).resolve().parent
PREFLIGHT = STAGE / "preflight.json"
DATA = "examples/minigrid_affine_train/episodes.json"
ARGS = [
    "--example-affine-adaptation",
    "--all-old-tasks",
    "--output",
    str(STAGE / "actual.json"),
]
SOURCES = (
    "scripts/run_minigrid_linear_fit_control.py",
    "scripts/minigrid_affine_workflow.py",
    "src/adapters/minigrid_context_linear_learner.py",
    "src/adapters/minigrid_context_linear_policy.py",
    "src/adapters/minigrid_policy_evaluation.py",
    "src/adapters/minigrid_train_collection.py",
    "src/adapters/minigrid_train_catalogue.py",
    "src/adapters/minigrid_affine_probe.py",
    "src/adapters/minigrid_affine_rehearsal.py",
    "src/adapters/minigrid_learnability.py",
    "src/adapters/minigrid_learning_pilot.py",
    "src/core/categorical_linear_fit.py",
    "src/core/categorical_probability_scores.py",
    "src/core/minigrid_key_door.py",
    "src/core/minigrid_context_encoding.py",
    "src/core/minigrid_invariant_encoding.py",
    "src/core/minigrid_cue_relative_encoding.py",
    "src/core/minigrid_public_history.py",
    "src/core/demonstration_episode.py",
    "src/core/demonstration_schedule_witness.py",
    "src/core/experience.py",
    "src/core/actor_ports.py",
    "src/core/learner_ports.py",
    "src/core/probe_decision_diagnostics.py",
    "src/app/coupled_attribution.py",
    "src/app/actor_shadow.py",
    "src/app/experience_inbox.py",
    "src/app/probe_return_phase.py",
    "src/app/toy_execution_budget.py",
    "src/app/fresh_task_probe.py",
    "src/app/probe_training_readouts.py",
    "src/infra/minigrid_key_door.py",
    "src/infra/minigrid_memory.py",
    "src/infra/minigrid_affine_example.py",
    "src/shared/process_memory.py",
    DATA,
)
DRIVERS = ("producer.py", "case_checks.py", "analysis.py", "PROTOCOL.md", "launch.py")
VERSIONS = {"numpy": "2.4.6", "minigrid": "3.1.0", "gymnasium": "1.2.3", "pygame-ce": "2.5.7"}


def stage_bytes():
    return sum(
        p.stat().st_size
        for p in STAGE.rglob("*")
        if p.is_file() and not p.is_relative_to(STAGE / "cache")
    )


def require_sources():
    receipt = json.loads(PREFLIGHT.read_bytes())
    assert receipt["complete"] is True and receipt["sources"] == list(SOURCES)
    assert set(receipt["source_sha256"]) == set(SOURCES)
    assert set(receipt["driver_sha256"]) == set(DRIVERS)
    for name, digest in receipt["source_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
    for name, digest in receipt["driver_sha256"].items():
        assert hashlib.sha256((STAGE / name).read_bytes()).hexdigest() == digest


def preflight():
    begin = time.monotonic()
    assert os.name == "nt" and str(ROOT).startswith("D:\\") and sys.version_info[:2] == (3, 14)
    assert not any(
        (STAGE / n).exists()
        for n in ("native.attempted", "actual.json", "captured.json.gz", "work.json")
    )
    assert len(set(SOURCES)) == len(SOURCES)
    assert {n: importlib.metadata.version(n) for n in VERSIONS} == VERSIONS
    for name in (*SOURCES, *(str(STAGE / n) for n in DRIVERS)):
        if str(name).endswith(".py"):
            ast.parse(Path(name).read_text(encoding="utf-8-sig"))
    raw = json.loads((ROOT / DATA).read_bytes())["training_sources"]
    assert len(raw) == 6 and all(
        e["role"] == "train" and e["num_classes"] == 7 and len(e["transitions"]) == 9 for e in raw
    )
    assert not any(
        n.split(".")[0] in ("numpy", "torch", "src", "scripts", "minigrid", "gymnasium")
        for n in sys.modules
    )
    from ctypes import wintypes

    class Memory(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("peak", "working", "a", "b", "c", "d", "e", "f")
        ]

    memory = Memory()
    memory.cb = ctypes.sizeof(memory)
    kernel = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    query = getattr(ctypes, "WinDLL")("psapi", use_last_error=True).GetProcessMemoryInfo
    query.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD)
    assert query(kernel.GetCurrentProcess(), ctypes.byref(memory), ctypes.sizeof(memory))
    result: dict[str, Any] = dict(
        complete=True,
        seconds=time.monotonic() - begin,
        peak_bytes=int(memory.peak),
        versions=VERSIONS,
        python=sys.version,
        argv=ARGS,
        sources=list(SOURCES),
        source_sha256={n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in SOURCES},
        driver_sha256={n: hashlib.sha256((STAGE / n).read_bytes()).hexdigest() for n in DRIVERS},
        project_numeric_imports=False,
    )
    assert query(kernel.GetCurrentProcess(), ctypes.byref(memory), ctypes.sizeof(memory))
    result["peak_bytes"] = int(memory.peak)
    result["seconds"] = time.monotonic() - begin
    assert result["seconds"] <= 30 and result["peak_bytes"] <= 128 * 1024**2
    with PREFLIGHT.open("x") as out:
        json.dump(result, out, indent=2)
    print(
        json.dumps({k: v for k, v in result.items() if k not in ("source_sha256", "driver_sha256")})
    )


if sys.argv[1:] == ["--preflight"]:
    preflight()
    raise SystemExit(0)
assert not sys.argv[1:] and os.name == "nt" and str(ROOT).startswith("D:\\")
assert any(
    line.strip() == "PRE GO"
    for line in (STAGE / "REVIEW-PRE.md").read_text(encoding="utf8").splitlines()
)
(STAGE / "native.attempted").open("x").close()
started = time.monotonic()
try:
    require_sources()
except BaseException as caught:
    failure: dict[str, Any] = dict(
        exit=1,
        qualified=False,
        budget_ok=False,
        pre_admission=True,
        error=f"source binding {type(caught).__name__}: {caught}",
        seconds=time.monotonic() - started,
        counts={},
        returned={},
        information={},
        saved_evidence_pins={},
        model_environment_work=0,
    )
    (STAGE / "work.json").open("x").write(json.dumps(failure, indent=2))
    (STAGE / "SPENT.txt").open("x").write(failure["error"])
    raise
sys.path.insert(0, str(ROOT))
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "2"
from src.shared.process_memory import ProcessRssSampler

CAPS = dict(
    updates=10,
    update_rows=252,
    cold=10,
    cold_rows=252,
    warm=0,
    warm_rows=0,
    solves=10,
    solve_rows=252,
    products=10,
    product_rows=252,
    minimum_design=0,
    predict=304,
    predict_rows=904,
    core_predict=304,
    core_rows=904,
    probability=304,
    probability_rows=904,
    metrics=48,
    metric_rows=648,
    projections=50000,
    decisions=24,
    decision_rows=432,
    owner_init=32,
    owner_restore=128,
    owner_fork=32,
    copies=30000,
    validations=40000,
    snapshot=20000,
    coefficient_values=100000000,
    teachers=36,
    constructions=20,
    resets=20,
    gym_seeding=20,
    steps=292,
    closes=40,
    pickle_calls=100000,
    pickle_bytes=2 * 1024**3,
    forbidden=0,
)
counts, returned = dict.fromkeys(CAPS, 0), dict.fromkeys(CAPS, 0)
closed_owners: set[int] = set()
environment_owners: list[Any] = []  # At most twenty references prevent lifetime ID reuse.
blocked: list[str] = []
captured: dict[str, Any] = {}
information: dict[str, Any] = {}
saved_pins: dict[str, tuple] = {}
finished = threading.Event()
status, error, qualified = 1, None, False
cli_exit: int | str | None = None


def charge(values):
    for key, value in values.items():
        counts[key] += value
    if any(counts[k] > v for k, v in CAPS.items()):
        raise RuntimeError("original native observation allowance spent")


def observe(original, key, rows=None, extra_products=0):
    @wraps(original)
    def call(*args, **kwargs):
        values = {key: 1}
        if rows is not None:
            values[rows[0]] = len(args[rows[1]])
        if extra_products:
            values.update(products=extra_products, product_rows=extra_products * len(args[0]))
        charge(values)
        value = original(*args, **kwargs)
        for k, v in values.items():
            returned[k] += v
        return value

    return call


def replace_aliases(original, replacement):
    for module in tuple(sys.modules.values()):
        if not getattr(module, "__name__", "").startswith(("src.", "scripts.", "gymnasium.")):
            continue
        for name, value in tuple(vars(module).items()):
            if value is original:
                setattr(module, name, replacement)


def work(peak):
    seconds = time.monotonic() - started
    return dict(
        exit=status,
        cli_exit=cli_exit,
        error=error,
        qualified=qualified,
        seconds=seconds,
        peak_bytes=peak,
        counts=counts,
        returned=returned,
        caps=CAPS,
        closed_owners=len(closed_owners),
        blocked=blocked,
        information=information,
        saved_evidence_pins=saved_pins,
        argv=ARGS,
        budget_ok=seconds <= 180
        and 0 < peak <= 512 * 1024**2
        and not blocked
        and all(counts[k] <= v for k, v in CAPS.items()),
        scope="one original cold matched rehearsal with all-old games; scheduled products/API snapshots/pickle visits, not allcopies/FLOPs/heap/OSIO; endpoint comparison, no native before/recovery/CPC/efficiency claim",
    )


class BlockHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("torch", "torchvision", "mani_skill", "sapien"):
            blocked.append(fullname)
            raise RuntimeError("unrelated neural/robot imports forbidden")


sys.meta_path.insert(0, BlockHeavy())
with ProcessRssSampler(interval_seconds=0.02) as sampler:

    def watchdog():
        while not finished.wait(0.02):
            if time.monotonic() - started > 180 or (sampler.peak_bytes or 0) > 512 * 1024**2:
                result = work(sampler.peak_bytes or 0)
                result.update(exit=2, qualified=False, error="outer time/RSS cap")
                (STAGE / "work.json").open("x").write(json.dumps(result, indent=2))
                (STAGE / "SPENT.txt").open("x").write("outer cap; no retry")
                os._exit(2)

    threading.Thread(target=watchdog, daemon=True).start()
    try:
        import numpy as np
        import pickle
        import random
        from dataclasses import asdict
        from copy import deepcopy
        from scripts import run_minigrid_linear_fit_control as entry
        from scripts import minigrid_affine_workflow as workflow
        import src.core.categorical_linear_fit as core
        import src.core.categorical_probability_scores as scoring
        import src.core.probe_decision_diagnostics as diagnostics
        import src.core.minigrid_context_encoding as context
        import src.core.minigrid_invariant_encoding as invariant
        import src.core.minigrid_cue_relative_encoding as relative
        import src.adapters.minigrid_context_linear_learner as port
        import src.core.minigrid_key_door as teacher
        import src.infra.minigrid_key_door as native
        import src.infra.minigrid_memory as environment
        import src.adapters.minigrid_policy_evaluation as evaluation
        import src.app.coupled_attribution as attribution
        import src.adapters.minigrid_affine_rehearsal as rehearsal
        import gymnasium.utils.seeding as seeding

        assert np.__version__ == "2.4.6"
        rng_before = (pickle.dumps(np.random.get_state()), random.getstate())
        for method in ("normal", "uniform", "rand", "randn", "default_rng", "seed", "set_state"):
            setattr(np.random, method, observe(getattr(np.random, method), "forbidden"))
        for name, value in tuple(vars(entry).items()):
            if name.startswith("_qualified_") and callable(value):
                setattr(entry, name, observe(value, "forbidden"))
        replace_aliases(
            core.predict_categorical_linear_logits,
            observe(core.predict_categorical_linear_logits, "forbidden"),
        )
        np.linalg.lstsq = observe(np.linalg.lstsq, "solves", ("solve_rows", 0))
        for original, key, rows, extra in (
            (core.fit_categorical_linear, "cold", ("cold_rows", 0), 0),
            (core.update_categorical_linear, "warm", ("warm_rows", 1), 0),
            (core._solve_design, "products", ("product_rows", 0), 0),
            (core._solve_minimum_change, "minimum_design", None, 2),
            (core.predict_categorical_linear, "core_predict", ("core_rows", 1), 0),
            (core._predict_design, "probability", ("probability_rows", 0), 0),
            (scoring.probability_scores, "metrics", ("metric_rows", 1), 0),
            (diagnostics.decision_class_diagnostics, "decisions", ("decision_rows", 1), 0),
            (context.context_public_history, "projections", None, 0),
            (invariant.canonicalize_public_history, "projections", None, 0),
            (relative.cue_relative_public_history, "projections", None, 0),
            (port.copy_context_linear_training_snapshot, "copies", None, 0),
            (seeding.np_random, "gym_seeding", None, 0),
        ):
            replace_aliases(original, observe(original, key, rows, extra))
        setattr(
            core.CategoricalLinearFit,
            "__post_init__",
            observe(core.CategoricalLinearFit.__post_init__, "validations"),
        )
        owner = port.ContextLinearLearner
        for name, key, rows in (
            ("restore_state", "owner_restore", None),
            ("fork", "owner_fork", None),
            ("_train_batch", "updates", ("update_rows", 1)),
            ("predict", "predict", ("predict_rows", 1)),
        ):
            wrapper = observe(getattr(owner, name), key, rows)
            if name == "fork":
                wrapper._observed_368 = True
            setattr(owner, name, wrapper)
        raw_init = observe(owner.__init__, "owner_init")

        def initialize(self):
            raw_init(self)
            cls = type(self)
            fork = cls.__dict__.get("fork")
            if fork is not None and not getattr(fork, "_observed_368", False):
                wrapper = observe(fork, "owner_fork")
                wrapper._observed_368 = True
                setattr(cls, "fork", wrapper)

        setattr(owner, "__init__", initialize)
        original_snapshot = owner.snapshot_state

        def snapshot(self):
            charge(dict(snapshot=1))
            value = original_snapshot(self)
            size = sum(sum(len(r) for r in h.coefficients) for h in value.heads if h is not None)
            charge(dict(coefficient_values=size))
            returned["snapshot"] += 1
            returned["coefficient_values"] += size
            return value

        setattr(owner, "snapshot_state", snapshot)
        setattr(
            teacher.CueKeyDoorTeacher,
            "choose_action",
            observe(teacher.CueKeyDoorTeacher.choose_action, "teachers"),
        )
        setattr(
            native.MiniGridKeyDoor,
            "__init__",
            observe(native.MiniGridKeyDoor.__init__, "constructions"),
        )
        original_reset = observe(environment._MiniGridEpisode.__init__, "resets")

        def reset(self, *args, **kwargs):
            result = original_reset(self, *args, **kwargs)
            environment_owners.append(self)
            return result

        setattr(environment._MiniGridEpisode, "__init__", reset)
        setattr(
            environment._MiniGridEpisode,
            "step",
            observe(environment._MiniGridEpisode.step, "steps"),
        )
        original_close = observe(environment._MiniGridEpisode.close, "closes")

        def close(self):
            was_closed = self._closed
            result = original_close(self)
            if not was_closed and self._closed is True:
                closed_owners.add(id(self))
            return result

        setattr(environment._MiniGridEpisode, "close", close)
        raw_pickle = pickle.dumps

        def serialized(*args, **kwargs):
            charge(dict(pickle_calls=1))
            value = raw_pickle(*args, **kwargs)
            charge(dict(pickle_bytes=len(value)))
            returned["pickle_calls"] += 1
            returned["pickle_bytes"] += len(value)
            return value

        pickle.dumps = serialized

        def authority(budget):
            return (
                id(budget),
                id(budget.budget),
                asdict(budget.budget),
                id(budget.clock),
                budget.started_at,
                id(budget.process_rss_sampler),
                id(budget.progress),
            )

        original_stream_init = attribution.AttributionStream.__init__

        def stream_init(self, source, training, heldout, *args, **kwargs):
            assert heldout == () and kwargs["training_only"] is True
            assert "source" not in captured
            captured["source"] = (
                self,
                source,
                source.snapshot_state(),
                kwargs["actor"],
                kwargs["actor"].snapshot_state(),
                authority(kwargs["budget"]),
            )
            return original_stream_init(self, source, training, heldout, *args, **kwargs)

        setattr(attribution.AttributionStream, "__init__", stream_init)
        original_compare = rehearsal.compare_private_rehearsal

        def matched(episodes, state, probe_episodes, **kwargs):
            assert kwargs["fresh_reference"] is True
            captured["reference"] = deepcopy(state)
            return original_compare(episodes, state, probe_episodes, **kwargs)

        setattr(rehearsal, "compare_private_rehearsal", matched)
        original_generic = rehearsal.run_fresh_task_probe

        def private(source, state, *args, **kwargs):
            budget = kwargs["budget"]
            pin = authority(budget)
            before = source.snapshot_state()
            index = len(information.setdefault("private_births", []))
            information["private_births"].append(
                dict(started_at=budget.started_at, limits=asdict(budget.budget))
            )
            result = original_generic(source, state, *args, **kwargs)
            information.setdefault("private_authority_flags", []).append(
                authority(budget) == pin
                and budget.updates_completed == 2
                and budget.replay_examples_completed == (0 if index == 0 else 54)
                and source.snapshot_state() == before
            )
            return result

        setattr(rehearsal, "run_fresh_task_probe", private)
        original_evaluate = evaluation.evaluate_context_linear_rehearsal_checkpoint

        def evaluate(source, state, **kwargs):
            assert kwargs["include_old_tasks"] is True and kwargs["arm"] in (
                "current_only",
                "joint_ABC_F",
            )
            budget = kwargs["budget"]
            pin = authority(budget)
            before = source.snapshot_state()
            captured.setdefault("endpoints", []).append(deepcopy(state))
            information.setdefault("readout_births", []).append(
                dict(started_at=budget.started_at, limits=asdict(budget.budget))
            )
            information.setdefault("readout_owner_ids", []).append(id(budget))
            result = original_evaluate(source, state, **kwargs)
            information.setdefault("readout_authority_flags", []).append(
                authority(budget) == pin
                and budget.updates_completed == budget.replay_examples_completed == 0
                and source.snapshot_state() == before
            )
            return result

        replace_aliases(original_evaluate, evaluate)
        original_run = workflow.run_workflow

        def run(**kwargs):
            report = original_run(**kwargs)
            captured["report"] = report
            return report

        setattr(workflow, "run_workflow", run)
        sys.argv = ["control", *ARGS]
        try:
            entry.main()
            cli_exit = 0
        except SystemExit as caught:
            cli_exit = caught.code
            raise
        report = captured["report"]
        live, source, initial, actor, actor_state, birth = captured["source"]
        information["source_authority_unchanged"] = authority(live._budget) == birth
        information["source_birth"] = dict(started_at=birth[4], limits=birth[2])
        information["source_final"] = dict(
            started_at=live._budget.started_at,
            last_clock=live._budget.last_clock,
            updates=live._budget.updates_completed,
            replay_rows=live._budget.replay_examples_completed,
        )
        information["source_actor_unchanged"] = (
            live._learner is source
            and live._runtime.actor is actor
            and source.snapshot_state() == initial
            and actor.snapshot_state() == actor_state
        )
        information["source_handoff_matches"] = (
            asdict(captured["reference"]) == report["training"]["endpoints"][-1]["state"]
        )
        information["probe_handoff_matches"] = [
            asdict(state) for state in captured["endpoints"]
        ] == [arm["native_endpoint"] for arm in report["private_comparison"]["arms"]]
        information["probe_authority_unchanged"] = information["private_authority_flags"] == [
            True,
            True,
        ]
        information["readout_authority_unchanged"] = information["readout_authority_flags"] == [
            True,
            True,
        ]
        information["shared_readout_owner"] = len(set(information["readout_owner_ids"])) == 1
        information["rng_unchanged"] = (
            pickle.dumps(np.random.get_state()),
            random.getstate(),
        ) == rng_before
        require_sources()
        validate_case(report, counts, returned, information, len(closed_owners))
        qualified, status = True, 0
    except BaseException as caught:
        error = f"{type(caught).__name__}: {caught}"
    finally:
        try:
            if "report" in captured:
                raw = json.dumps(captured["report"], allow_nan=False).encode()
                assert len(raw) <= 8 * 1024**2 and stage_bytes() + len(raw) + 65536 <= 16 * 1024**2
                (STAGE / "captured.json.gz").open("xb").write(gzip.compress(raw, mtime=0))
                if status == 0:
                    saved_pins.update(pin_saved(STAGE, json.loads(raw)))
                    require_saved(STAGE, saved_pins)
        except BaseException as caught:
            qualified, status = False, 1
            error = f"capture {type(caught).__name__}: {caught}"
        finished.set()
result = work(sampler.peak_bytes or 0)
(STAGE / "work.json").open("x").write(json.dumps(result, indent=2))
(STAGE / "SPENT.txt").open("x").write(error or "sole case spent; no retry")
assert stage_bytes() <= 16 * 1024**2
print(json.dumps(result))
raise SystemExit(status if result["budget_ok"] else 2)
