"""Test recurrent exit recall across native movement, key pickup and turns."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
from time import monotonic
from typing import Any

from scripts import run_minigrid_exit_memory as prior
from scripts import run_minigrid_exit_vision as vision
from scripts import run_minigrid_key_balance as balance
from scripts import run_minigrid_matched_transfer as matched
from scripts import run_minigrid_recurrent_transfer as base
from scripts.run_minigrid_key_balance import Row
from src.adapters.minigrid_exit_memory import ExitMemory, training_views
from src.adapters.minigrid_exit_recall import (
    ExitRecall,
    MODES,
    Sequence,
    TRAIN_VIEWS,
    UPDATES,
    sequences,
)
from src.adapters.minigrid_exit_sensor import sense_exit
from src.adapters.minigrid_exit_shutter import _heading, pooled_preview, shutter
from src.adapters.minigrid_exit_vision import ExitVision, exit_features
from src.adapters.minigrid_return_gru import Observation, ReturnGRU
from src.shared.process_memory import ProcessRssSampler
from src.shared.torch_runtime import require_torch

ARMS = ("one_frame", "recall", "reset")
FRESH = tuple(range(76, 88))
VIEWS = (("clear", 2), *((m, d) for d in range(2, 7) for m in MODES), ("obscured", 7))
MAX_SECONDS = 900
MAX_REPORT = 48 * 1024**2
Model = ExitMemory | ExitRecall


def schedule(mode: str, distance: int) -> tuple:
    if (mode, distance) not in VIEWS:
        raise ValueError("unknown viewing condition")
    if mode == "clear":
        return vision.PROBES
    # The shortest approach starts five cells from the door. A six-cell
    # glimpse cannot occur there. Keep every room for the no-glimpse control.
    return tuple(p for p in prior.SHIFTED if distance != 6 or p[1].start_row >= 7)


def cohorts(indexed: bool) -> dict[str, tuple[int, ...]]:
    if indexed:
        return {"indexed": (*vision.SEEDS, *FRESH), "recall": FRESH}
    return {arm: vision.SEEDS for arm in ARMS}


def describe(*, indexed: bool = False) -> Row:
    protocol = vision.describe()
    protocol.update(
        study="R4.2-632",
        arms=ARMS,
        train_views=TRAIN_VIEWS,
        probe_views=[dict(mode=m, distance=d, count=len(schedule(m, d))) for m, d in VIEWS],
        shutter="2 unchanged, 3..6 one aligned depth, 7 no distant view",
        memory="bias-free GRU(2,8) on earlier previews, 13-32 ReLU-2 repair plus signed 3-logit visual skip",
        learning="192 full-batch Adam updates at .03, binary cross entropy on real sequence frames",
        limits=dict(
            resets=14432,
            steps=230912,
            steps_per_episode=16,
            updates=11520,
            seconds=MAX_SECONDS,
            rss_bytes=base.MAX_RSS,
            report_bytes=MAX_REPORT,
        ),
    )
    protocol.pop("masked")
    if indexed:
        protocol.update(
            study="R4.2-634",
            arms=tuple(cohorts(True)),
            indexed="Shared GRU weights, four states indexed by public heading",
        )
        protocol["seeds"]["model"] = cohorts(True)
        protocol["limits"]["updates"] = 18432
    return protocol


class Camera:
    """A fresh camera per episode keeps sensor settings outside learned state."""

    def __init__(
        self, model: Model, mode: str, distance: int, *, reset: bool, indexed: bool = False
    ) -> None:
        self.model, self.mode, self.distance, self.reset = model, mode, distance, reset
        self.indexed = indexed
        self.initial: float | None = None
        self.seen: list[bytes] = []
        self.frames: list[int] = []
        self.inputs: list[int] = []
        self.previews: list[int] = []

    def act(self, observation: Observation, hidden: Any) -> tuple[int, Any]:
        if self.initial is None:
            self.initial = observation[-1]
        sensed = sense_exit(shutter(observation, self.initial, self.distance), self.mode)
        if isinstance(self.model, ExitRecall):
            action, state, frame, inputs = self.model.step(
                sensed, hidden, reset=self.reset, indexed=self.indexed
            )
        else:
            action, state, frame, inputs = self.model.step(sensed, hidden)
        self.frames.append(prior._mask(frame))
        self.inputs.append(prior._mask(inputs))
        self.previews.append(prior._mask(pooled_preview(sensed)))
        self.seen.append(pack("<148d", *sensed))
        return action, state

    def audit(self, trace: base.Trace, row: Row) -> None:
        """After closure, measure actual signal age and hash the entire intervening view."""
        if (
            not len(trace)
            == len(self.frames)
            == len(self.inputs)
            == len(self.seen)
            == len(self.previews)
        ):
            raise ValueError("incomplete camera receipt")
        row.update(feature_masks=self.frames, repair_inputs=self.inputs, previews=self.previews)
        if self.indexed:
            row["headings"] = [_heading(obs[-1]) for obs, _, _ in trace]
        for i, (obs, _, _) in enumerate(trace):
            bits = exit_features(obs, rich=True)
            if bits[-5] and any(bits[-2:]):
                last = next((j for j in reversed(range(i)) if self.previews[j]), None)
                start = 0 if last is None else last + 1
                row.update(
                    decision=i,
                    target_bearing=prior._mask(bits[-2:]),
                    lag=None if last is None else i - last,
                    interval_sha256=sha256(b"".join(self.seen[start : i + 1])).hexdigest(),
                )
                break


def _training_delays(examples: tuple[Sequence, ...]) -> dict[str, int]:
    """Verify the delay distribution from actual replay inputs, including repeated views."""
    counts: Counter[str] = Counter()
    for seq in examples:
        lag = None
        for current, previous, target in seq:
            if any(previous):
                lag = 1
            elif lag is not None:
                lag += 1
            if current[0] and any(target) and current[-2:] != target:
                counts[str(lag)] += 1
                break
    return dict(counts)


def _fit(
    train: base.Study,
    data: tuple[base.Trace, ...],
    report: Row,
    rich: dict[int, ExitVision],
    models: dict[str, dict[int, Model]],
) -> None:
    views = training_views(data, train.guard) if "one_frame" in models else ()
    recurrent = sequences(data, train.guard)
    report["training_delays"] = _training_delays(recurrent)
    if ("one_frame" in models and len(views) != 870) or sum(map(len, recurrent)) != 2030:
        raise ValueError("unexpected training replay")
    for seed, visual in rich.items():
        train.guard()
        if "one_frame" in models:
            baseline = models["one_frame"][seed] = ExitMemory(visual, seed=seed, history=True)
            report["one_frame"][seed] = dict(
                baseline.fit(views, train.guard), weights=baseline.digest()
            )
        memory = models["recall"][seed] = ExitRecall(visual, seed=seed)
        report["recall"][seed] = dict(memory.fit(recurrent, train.guard), weights=memory.digest())
        if visual.digest() != report["rich"][seed]["weights"] or any(
            m.updates != UPDATES or m.updates_attempted != UPDATES
            for m in (group[seed] for group in models.values())
        ):
            raise ValueError("repair changed frozen policy or fit work")


def _probe(
    train: base.Study, report: Row, name: str, seed: int, model: Model, mode: str, distance: int
) -> None:
    study = base.Study(train.guard)
    study.stages.extend(train.stages)
    probes = schedule(mode, distance)
    label = f"{mode}_{distance}"
    arm = report["arms"][name]
    record: Row = dict(episodes=study.rows)
    arm["probes"].setdefault(seed, {})[label] = record
    try:
        for group, room, cue in probes:
            camera = Camera(model, mode, distance, reset=name == "reset", indexed=name == "indexed")
            trace = study.play(room, cue, "recurrent", group, camera)
            row = study.rows[-1]
            matched._diagnose(trace, row, room)
            camera.audit(trace, row)
    finally:
        record["work"] = asdict(study.work)
    balance._check_work(study, len(probes), training=False)
    source = "one_frame" if name == "one_frame" else "recall"
    if model.digest() != report[source][seed]["weights"] or any(
        m.updates != n or m.updates_attempted != n
        for m, n in (
            (model, UPDATES),
            (model.vision, vision.UPDATES),
            (model.vision.policy, base.UPDATES),
        )
    ):
        raise ValueError("probe changed frozen weights or work")
    arm["scores"].setdefault(seed, {})[label] = matched._scores(study.rows, probes)


def run(*, indexed: bool = False) -> Row:
    started = monotonic()
    memory = ProcessRssSampler(interval_seconds=0.01)

    def guard() -> None:
        if (
            memory.sample() is None
            or memory.peak_bytes is None
            or memory.peak_bytes > base.MAX_RSS
            or monotonic() - started >= MAX_SECONDS
        ):
            raise RuntimeError("exit recall study exceeded resources or RSS unavailable")

    train, shifted = base.Study(guard), base.Study(guard)
    policies: dict[int, ReturnGRU] = {}
    rich: dict[int, ExitVision] = {}
    models: dict[str, dict[int, Model]] = {"one_frame": {}, "recall": {}}
    if indexed:
        models.pop("one_frame")
    groups = cohorts(indexed)
    arms: dict[str, Row] = {name: dict(probes={}, scores={}) for name in groups}
    report: Row = dict(
        status="incomplete",
        protocol=describe(indexed=indexed),
        training=train.rows,
        stages=train.stages,
        shifted=shifted.rows,
        rich={},
        one_frame={},
        recall={},
        arms=arms,
    )
    if indexed:
        report.pop("one_frame")
    try:
        with memory:
            guard()
            if require_torch().get_num_threads() != 1:
                raise RuntimeError("set OMP_NUM_THREADS=MKL_NUM_THREADS=1 before launch")
            if sum(len(schedule(*v)) for v in VIEWS) != 400:
                raise ValueError("unexpected probe count")
            seeds = tuple(sorted(set().union(*groups.values())))
            data = prior._fit_vision(train, shifted, report, policies, rich, seeds=seeds)
            _fit(train, data, report, rich, models)
            for name, cohort in groups.items():
                source = "one_frame" if name == "one_frame" else "recall"
                for seed in cohort:
                    model = models[source][seed]
                    for mode, distance in VIEWS:
                        _probe(train, report, name, seed, model, mode, distance)
            guard()
        guard()
        report["status"] = "complete"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"[:512]
    report.update(
        train_work=asdict(train.work),
        shifted_work=asdict(shifted.work),
        base_work=prior._work(policies),
        rich_work=prior._work(rich),
        repair_work={k: prior._work(v) for k, v in models.items()},
        process_rss=asdict(memory.snapshot()) if memory.peak_bytes is not None else None,
        elapsed_seconds=monotonic() - started,
    )
    if report["elapsed_seconds"] >= MAX_SECONDS:
        report.update(status="incomplete", reason="terminal time budget exceeded")
    if report["status"] != "complete":
        for arm in arms.values():
            arm.pop("scores")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--indexed", action="store_true", help="Run the separate #634 direction study"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.describe:
        print(json.dumps(describe(indexed=args.indexed), indent=2))
        return 0
    with args.output.open("x", encoding="utf8", newline="\n") as output:
        report = run(indexed=args.indexed)
        body = json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
        if len(body.encode()) > MAX_REPORT:
            raise ValueError("exit recall report exceeds fixed output budget")
        output.write(body)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
