"""One existing isolated-probe command, fully charged; no retry or new runner."""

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

from checks import (
    INPUTS,
    SOURCE,
    TRAIN,
    CONTROL,
    file_pin,
    identity,
    require_bindings,
    pin_saved,
    require_saved,
    validate_case,
)

ROOT = Path.cwd().resolve()
STAGE = Path(__file__).resolve().parent
ARGS = [
    "--context-linear-probe",
    "--probe-update",
    "minimum_change",
    "--source",
    TRAIN,
    "--retained-source",
    SOURCE,
    "--output",
    str(STAGE / "actual.json"),
]
SOURCES = (
    "scripts/run_minigrid_linear_fit_control.py",
    "src/adapters/minigrid_affine_probe.py",
    "src/adapters/minigrid_context_linear_learner.py",
    "src/adapters/minigrid_context_linear_policy.py",
    "src/adapters/minigrid_train_catalogue.py",
    "src/adapters/minigrid_learnability.py",
    "src/adapters/minigrid_learning_pilot.py",
    "src/core/categorical_linear_fit.py",
    "src/core/categorical_probability_scores.py",
    "src/core/probe_decision_diagnostics.py",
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
    "src/app/fresh_task_probe.py",
    "src/app/probe_training_readouts.py",
    "src/app/coupled_attribution.py",
    "src/app/probe_return_phase.py",
    "src/app/toy_execution_budget.py",
    "src/infra/minigrid_key_door.py",
    "src/infra/minigrid_memory.py",
    "src/shared/process_memory.py",
    SOURCE,
    TRAIN,
    CONTROL,
)
DRIVERS = ("producer.py", "checks.py", "analysis.py", "PROTOCOL.md")
VERSIONS = {"numpy": "2.4.6", "minigrid": "3.1.0", "gymnasium": "1.2.3", "pygame-ce": "2.5.7"}


def windows_peak():
    from ctypes import wintypes

    class Memory(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("peak", "working", "a", "b", "c", "d", "e", "f")
        ]

    m = Memory()
    m.cb = ctypes.sizeof(m)
    kernel = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    query = getattr(ctypes, "WinDLL")("psapi", use_last_error=True).GetProcessMemoryInfo
    query.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD)
    assert query(kernel.GetCurrentProcess(), ctypes.byref(m), ctypes.sizeof(m))
    return int(m.peak)


def preflight():
    begin = time.monotonic()
    assert os.name == "nt" and str(ROOT).startswith("D:\\") and sys.version_info[:3] == (3, 14, 7)
    assert not any(
        (STAGE / n).exists()
        for n in ("native.attempted", "actual.json", "captured.json.gz", "work.json")
    )
    assert len(set(SOURCES)) == len(SOURCES)
    assert {n: importlib.metadata.version(n) for n in VERSIONS} == VERSIONS
    for name in (*SOURCES, *(str(STAGE / n) for n in DRIVERS)):
        if str(name).endswith(".py"):
            ast.parse(Path(name).read_text(encoding="utf-8-sig"))
    pins = {name: file_pin(ROOT / name) for name in INPUTS}
    assert all((pin[2], pin[-1]) == INPUTS[name] for name, pin in pins.items())
    source = json.loads((ROOT / SOURCE).read_bytes())
    selected = source["arms"][1]["last_checkpoint"]["state"]
    assert source["status"] == "complete" and selected["completed_updates"] == 6
    assert selected["training_examples"] == 108 and [h["fit_rows"] for h in selected["heads"]] == [
        27,
        27,
    ]
    train = json.loads((ROOT / TRAIN).read_bytes())["training_sources"]
    assert len(train) == 6 and all(
        e["role"] == "train" and len(e["transitions"]) == 9 for e in train
    )
    control = json.loads((ROOT / CONTROL).read_bytes())
    assert control["status"] == "complete" and control["runtime"]["numpy"] == "2.4.6"
    assert control["source_bindings"]["after_c_sha256"] == INPUTS[SOURCE][1]
    assert control["source_bindings"]["training_sha256"] == INPUTS[TRAIN][1]
    assert not any(
        n.split(".")[0] in ("numpy", "torch", "src", "scripts", "gymnasium", "minigrid")
        for n in sys.modules
    )
    result: dict[str, Any] = dict(
        complete=True,
        versions=VERSIONS,
        python=sys.version,
        argv=ARGS,
        sources=list(SOURCES),
        input_pins=pins,
        source_sha256={n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in SOURCES},
        driver_sha256={n: hashlib.sha256((STAGE / n).read_bytes()).hexdigest() for n in DRIVERS},
        project_numeric_imports=False,
    )
    result["peak_bytes"] = windows_peak()
    result["seconds"] = time.monotonic() - begin
    assert result["seconds"] <= 30 and result["peak_bytes"] <= 128 * 1024**2
    with (STAGE / "preflight.json").open("x") as out:
        json.dump(result, out, indent=2)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("source_sha256", "driver_sha256", "input_pins")
            }
        )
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
    require_bindings(ROOT, STAGE, SOURCES, DRIVERS)
except BaseException as caught:
    failure: dict[str, Any] = dict(
        exit=1,
        cli_exit=None,
        qualified=False,
        budget_ok=False,
        pre_admission=True,
        error=f"source binding {type(caught).__name__}: {caught}",
        seconds=time.monotonic() - started,
        counts={},
        returned={},
        information={},
        closed_owners=0,
        saved_evidence_pins={},
        model_environment_work=0,
    )
    (STAGE / "work.json").open("x").write(json.dumps(failure, indent=2))
    (STAGE / "SPENT.txt").open("x").write(failure["error"])
    raise
preflight_receipt = json.loads((STAGE / "preflight.json").read_bytes())
sys.path.insert(0, str(ROOT))
for n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[n] = "2"
from src.shared.process_memory import ProcessRssSampler

CAPS = dict(
    updates=2,
    update_rows=18,
    cold=0,
    cold_rows=0,
    warm=2,
    warm_rows=18,
    solves=2,
    solve_rows=18,
    products=6,
    product_rows=54,
    minimum_design=2,
    predict=12,
    predict_rows=216,
    core_predict=12,
    core_rows=216,
    probability=12,
    probability_rows=216,
    metrics=12,
    metric_rows=216,
    decisions=12,
    decision_rows=216,
    projections=4096,
    owner_init=8,
    owner_restore=16,
    owner_fork=8,
    snapshot=4096,
    coefficient_values=20000000,
    copies=4096,
    validations=8192,
    constructions=4,
    resets=4,
    gym_seeding=8,
    teachers=64,
    steps=64,
    closes=8,
    source_decode=1,
    training_decode=1,
    source_reads=1024,
    source_byte_visits=2 * 1024**3,
    pickle_calls=10000,
    pickle_bytes=512 * 1024**2,
    forbidden=0,
)
counts, returned = dict.fromkeys(CAPS, 0), dict.fromkeys(CAPS, 0)
closed: set[int] = set()
owners: list[Any] = []
info: dict[str, Any] = {}
captured: dict[str, Any] = {}
saved_pins: dict[str, tuple] = {}
blocked: list[str] = []
finished = threading.Event()
status: int = 1
error: str | None = None
qualified = False
cli_exit: int | str | None = None


def charge(values):
    for key, value in values.items():
        counts[key] += value
    if any(counts[k] > v for k, v in CAPS.items()):
        raise RuntimeError("original observation allowance spent")


def observe(original, key, rows=None, extra=0):
    @wraps(original)
    def call(*args, **kwargs):
        values = {key: 1}
        if rows is not None:
            values[rows[0]] = len(args[rows[1]])
        if extra:
            values.update(products=extra, product_rows=extra * len(args[0]))
        charge(values)
        value = original(*args, **kwargs)
        for k, v in values.items():
            returned[k] += v
        return value

    return call


def aliases(original, replacement):
    for module in tuple(sys.modules.values()):
        if not getattr(module, "__name__", "").startswith(("src.", "scripts.", "gymnasium.")):
            continue
        for name, value in tuple(vars(module).items()):
            if value is original:
                setattr(module, name, replacement)


def stage_bytes():
    return sum(
        p.stat().st_size
        for p in STAGE.rglob("*")
        if p.is_file() and not p.is_relative_to(STAGE / "cache")
    )


def work(peak):
    seconds = time.monotonic() - started
    return dict(
        exit=status,
        cli_exit=cli_exit,
        qualified=qualified,
        error=error,
        seconds=seconds,
        peak_bytes=peak,
        counts=counts,
        returned=returned,
        caps=CAPS,
        closed_owners=len(closed),
        information=info,
        saved_evidence_pins=saved_pins,
        blocked=blocked,
        argv=ARGS,
        budget_ok=seconds <= 90
        and 0 < peak <= 512 * 1024**2
        and not blocked
        and all(counts[k] <= v for k, v in CAPS.items()),
        scope="one fixed disposable F fit/old TRAIN interference; named API/product/expected-source-byte/pickle visits, not allheap/FLOPs/copies/OSIO; no game/return/generalization/CPC/efficiency claim",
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
            if time.monotonic() - started > 90 or (sampler.peak_bytes or 0) > 512 * 1024**2:
                r = work(sampler.peak_bytes or 0)
                r.update(exit=2, qualified=False, error="outer time/RSS cap")
                (STAGE / "work.json").open("x").write(json.dumps(r, indent=2))
                (STAGE / "SPENT.txt").open("x").write("outer cap; no retry")
                os._exit(2)

    threading.Thread(target=watchdog, daemon=True).start()
    try:
        import numpy as np
        import pickle
        import random
        from copy import deepcopy
        from dataclasses import asdict
        from scripts import run_minigrid_linear_fit_control as entry
        import src.adapters.minigrid_affine_probe as binding
        import src.adapters.minigrid_context_linear_learner as port
        import src.core.categorical_linear_fit as core
        import src.core.categorical_probability_scores as scoring
        import src.core.probe_decision_diagnostics as diagnostics
        import src.core.minigrid_context_encoding as context
        import src.core.minigrid_invariant_encoding as invariant
        import src.core.minigrid_cue_relative_encoding as relative
        import src.core.minigrid_key_door as teacher
        import src.infra.minigrid_key_door as native
        import src.infra.minigrid_memory as environment
        import gymnasium.utils.seeding as seeding

        raw_pickle = pickle.dumps

        def serialized(*args, **kwargs):
            charge(dict(pickle_calls=1))
            value = raw_pickle(*args, **kwargs)
            charge(dict(pickle_bytes=len(value)))
            returned["pickle_calls"] += 1
            returned["pickle_bytes"] += len(value)
            return value

        pickle.dumps = serialized
        rng_before = (pickle.dumps(np.random.get_state()), random.getstate())
        np.linalg.lstsq = observe(np.linalg.lstsq, "solves", ("solve_rows", 0))
        for original, key, rows, extra in (
            (core.fit_categorical_linear, "cold", ("cold_rows", 0), 0),
            (core.update_categorical_linear, "warm", ("warm_rows", 1), 0),
            (core._solve_design, "products", ("product_rows", 0), 0),
            (core._solve_minimum_change, "minimum_design", None, 2),
            (core.predict_categorical_linear, "core_predict", ("core_rows", 1), 0),
            (core._predict_design, "probability", ("probability_rows", 0), 0),
            (core.predict_categorical_linear_logits, "forbidden", None, 0),
            (scoring.probability_scores, "metrics", ("metric_rows", 1), 0),
            (diagnostics.decision_class_diagnostics, "decisions", ("decision_rows", 1), 0),
            (context.context_public_history, "projections", None, 0),
            (invariant.canonicalize_public_history, "projections", None, 0),
            (relative.cue_relative_public_history, "projections", None, 0),
            (port.copy_context_linear_training_snapshot, "copies", None, 0),
            (seeding.np_random, "gym_seeding", None, 0),
        ):
            aliases(original, observe(original, key, rows, extra))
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
                wrapper._observed_370 = True
            setattr(owner, name, wrapper)
        raw_init = observe(owner.__init__, "owner_init")

        def initialize(self):
            raw_init(self)
            cls = type(self)
            fork = cls.__dict__.get("fork")
            if fork is not None and not getattr(fork, "_observed_370", False):
                wrapper = observe(fork, "owner_fork")
                wrapper._observed_370 = True
                setattr(cls, "fork", wrapper)

        setattr(owner, "__init__", initialize)
        raw_snapshot = owner.snapshot_state

        def snapshot(self):
            charge(dict(snapshot=1))
            value = raw_snapshot(self)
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
        raw_reset = observe(environment._MiniGridEpisode.__init__, "resets")

        def reset(self, *args, **kwargs):
            result = raw_reset(self, *args, **kwargs)
            owners.append(self)
            return result

        setattr(environment._MiniGridEpisode, "__init__", reset)
        setattr(
            environment._MiniGridEpisode,
            "step",
            observe(environment._MiniGridEpisode.step, "steps"),
        )
        raw_close = observe(environment._MiniGridEpisode.close, "closes")

        def close(self):
            was_closed = self._closed
            result = raw_close(self)
            if not was_closed and self._closed is True:
                closed.add(id(self))
            return result

        setattr(environment._MiniGridEpisode, "close", close)
        permitted = {"_qualified_after_c_bytes": SOURCE, "_qualified_capacity_train_bytes": TRAIN}

        def qualified_reader(original, name):
            path = ROOT / name
            pin = preflight_receipt["input_pins"][name]

            def read(*args, **kwargs):
                assert Path(args[0]).resolve() == path and identity(path) == tuple(pin[:5])
                values = dict(source_reads=1, source_byte_visits=pin[2])
                charge(values)
                value = original(*args, **kwargs)
                assert identity(path) == tuple(pin[:5])
                for k, v in values.items():
                    returned[k] += v
                return value

            return read

        for name, value in tuple(vars(entry).items()):
            if name.startswith("_qualified_") and callable(value):
                setattr(
                    entry,
                    name,
                    qualified_reader(value, permitted[name])
                    if name in permitted
                    else observe(value, "forbidden"),
                )
        entry._after_c_affine_state = observe(entry._after_c_affine_state, "source_decode")
        entry.read_training_sources = observe(entry.read_training_sources, "training_decode")

        def authority(budget):
            return (
                id(budget),
                id(budget.budget),
                asdict(budget.budget),
                id(budget.clock),
                budget.started_at,
                id(budget.progress),
                id(budget.process_rss_sampler),
            )

        raw_generic = binding.run_fresh_task_probe

        def generic(source, state, *args, **kwargs):
            budget = kwargs["budget"]
            pin = authority(budget)
            source_before = source.snapshot_state()
            info.update(birth_limits=pin[2], birth_started_at=pin[4])
            result = raw_generic(source, state, *args, **kwargs)
            info["authority_unchanged"] = authority(budget) == pin
            info["source_unchanged"] = source.snapshot_state() == source_before
            return result

        binding.run_fresh_task_probe = generic
        raw_run = binding.run_affine_fresh_probe

        def run(episodes, state, **kwargs):
            before = deepcopy(state)
            previous = kwargs["check_boundary"]

            def boundary():
                if time.monotonic() - started >= 80:
                    raise TimeoutError("prospective80s work stop; capture reserved")
                previous()

            kwargs["check_boundary"] = boundary
            result = raw_run(episodes, state, **kwargs)
            captured["report"] = result
            info["source_unchanged"] = info.get("source_unchanged") is True and state == before
            return result

        binding.run_affine_fresh_probe = run
        sys.argv = ["control", *ARGS]
        try:
            entry.main()
            cli_exit = 0
        except SystemExit as caught:
            cli_exit = caught.code
            raise
        info["rng_unchanged"] = (
            pickle.dumps(np.random.get_state()),
            random.getstate(),
        ) == rng_before
        require_bindings(ROOT, STAGE, SOURCES, DRIVERS)
        validate_case(captured["report"], counts, returned, info, len(closed))
        status, qualified = 0, True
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
            status, qualified, error = 1, False, f"capture {type(caught).__name__}: {caught}"
        finished.set()
result = work(sampler.peak_bytes or 0)
(STAGE / "work.json").open("x").write(json.dumps(result, indent=2))
(STAGE / "SPENT.txt").open("x").write(error or "sole case spent; no retry")
assert stage_bytes() <= 16 * 1024**2
print(json.dumps(result))
raise SystemExit(status if result["budget_ok"] else 2)
