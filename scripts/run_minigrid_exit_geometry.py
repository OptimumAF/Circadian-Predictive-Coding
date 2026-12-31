"""Measure false door predictions and closed-loop transfer across new floor plans."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic

from scripts import run_minigrid_exit_memory as prior
from scripts import run_minigrid_exit_recall as recall
from scripts import run_minigrid_exit_vision as vision
from scripts import run_minigrid_key_balance as balance
from scripts import run_minigrid_matched_transfer as matched
from scripts import run_minigrid_recurrent_transfer as base
from scripts.run_minigrid_cue_reward import CUES
from scripts.run_minigrid_key_balance import Row
from src.adapters.minigrid_exit_recall import ExitRecall, UPDATES, sequences
from src.adapters.minigrid_exit_shutter import shutter
from src.adapters.minigrid_exit_vision import ExitVision, exit_features
from src.adapters.minigrid_return_gru import ReturnGRU
from src.core.minigrid_key_door import (
    predefined_geometry_probe_layouts,
    predefined_geometry_train_layouts,
)
from src.shared.process_memory import ProcessRssSampler
from src.shared.torch_runtime import require_torch

SEEDS = tuple(range(64, 100))
ORIGINAL = (*vision.SEEDS, *recall.FRESH)
ARMS = ("indexed", "expanded", "anchored")
TRAIN = predefined_geometry_train_layouts()
PROBES = tuple(
    (room.geometry, room, cue) for room in predefined_geometry_probe_layouts() for cue in CUES
)
VIEWS = (
    ("clear", 2),
    ("obscured", 2),
    ("ambiguous", 2),
    ("obscured", 5),
    ("ambiguous", 5),
    ("obscured", 7),
)
MAX_SECONDS = 1200
MAX_REPORT = 64 * 1024**2
Models = dict[str, dict[int, ExitRecall]]


def describe() -> Row:
    return dict(
        study="R4.2-638",
        reference=recall.describe(indexed=True),
        arms=dict(
            indexed="#634",
            expanded="add cap TRAIN views",
            anchored="same cap data, subtract readout at zero state",
        ),
        seeds=dict(model=SEEDS, train=17, probe_test=23),
        cap=[dict(asdict(r), start=r.start_row, exit_column=r.exit_column) for r in TRAIN],
        transfer=[
            dict(asdict(r), start=r.start_row, exit_column=r.exit_column, shape=g, cue=c)
            for g, r, c in PROBES
        ],
        views=VIEWS,
        familiar="anchored seeds 64-87, original #634 schedule",
        limits=dict(
            resets=25192,
            steps=403072,
            steps_per_episode=16,
            updates=41472,
            seconds=MAX_SECONDS,
            rss_bytes=base.MAX_RSS,
            report_bytes=MAX_REPORT,
        ),
    )


def _demonstrate(cap: base.Study) -> tuple[base.Trace, ...]:
    traces = tuple(cap.play(room, cue, "teacher", "cap_train") for room in TRAIN for cue in CUES)
    balance._check_work(cap, 8, training=True)
    if any(row["total_return"] <= 0 for row in cap.rows):
        raise ValueError("failed cap demonstration")
    return traces


def _fit(
    train: base.Study,
    cap: base.Study,
    report: Row,
    data: tuple[base.Trace, ...],
    rich: dict[int, ExitVision],
    models: Models,
) -> None:
    original = sequences(data, train.guard)
    expanded = original + sequences(_demonstrate(cap), train.guard)
    if sum(map(len, original)) != 2030 or len(expanded) != 224:
        raise ValueError("unexpected replay schedule")
    report["training_delays"] = recall._training_delays(expanded)
    for seed, visual in rich.items():
        initial = set()
        for name in ARMS:
            train.guard()
            model = models[name][seed] = ExitRecall(visual, seed=seed, anchored=name == "anchored")
            initial.add(model.digest())
            more = name != "indexed"
            batch = expanded if more else original
            fit = model.fit(batch, train.guard, augmented=more)
            if not (
                model.updates == model.updates_attempted == UPDATES
                and fit["examples"] == sum(map(len, batch))
                and visual.digest() == report["rich"][seed]["weights"]
            ):
                raise ValueError("unexpected fit work or frozen policy change")
            report["arms"][name]["fits"][seed] = dict(fit, weights=model.digest())
        if len(initial) != 1:
            raise ValueError("unmatched initial parameters")


def _audit_doors(trace: base.Trace, row: Row, distance: int) -> None:
    """Only after closure. Compare each predicted bit to the view before hiding or mirroring."""
    if not len(trace) == len(row["feature_masks"]) == len(row["repair_inputs"]):
        raise ValueError("incomplete visual trace")
    targets = []
    for obs, _, _ in trace:
        view = shutter(obs, trace[0][0][-1], distance)
        targets.append(prior._mask(exit_features(view, rich=True)[-2:]))
    row["targets"] = targets


def _door_counts(rows: list[Row]) -> Row:
    frames = positives = false = missed = adjacent = spurious = 0
    for row in rows:
        for target, frame, inputs in zip(
            row["targets"], row["feature_masks"], row["repair_inputs"], strict=True
        ):
            predicted = frame >> 15
            frames += 1
            positives += target.bit_count()
            false += (predicted & ~target).bit_count()
            missed += (target & ~predicted).bit_count()
            if inputs & 6:  # public adjacent left/right channels
                adjacent += 1
                spurious += (predicted & ~target).bit_count()
    return dict(
        frames=frames,
        positive_bits=positives,
        false_bits=false,
        missed_bits=missed,
        adjacent_frames=adjacent,
        adjacent_false_bits=spurious,
    )


def _probe(
    train: base.Study,
    arm: Row,
    seed: int,
    model: ExitRecall,
    mode: str,
    distance: int,
    *,
    familiar: bool,
) -> None:
    study = base.Study(train.guard)
    study.stages.extend(train.stages)
    probes = recall.schedule(mode, distance) if familiar else PROBES
    label = f"{mode}_{distance}"
    record: Row = dict(episodes=study.rows)
    group = "familiar" if familiar else "transfer"
    arm[group].setdefault(seed, {})[label] = record
    try:
        for shape, room, cue in probes:
            camera = recall.Camera(model, mode, distance, reset=False, indexed=True)
            trace = study.play(room, cue, "recurrent", shape, camera)
            row = study.rows[-1]
            matched._diagnose(trace, row, room)
            camera.audit(trace, row)
            _audit_doors(trace, row, distance)
    finally:
        record["work"] = asdict(study.work)
    balance._check_work(study, len(probes), training=False)
    if model.digest() != arm["fits"][seed]["weights"] or any(
        m.updates != n or m.updates_attempted != n
        for m, n in (
            (model, UPDATES),
            (model.vision, vision.UPDATES),
            (model.vision.policy, base.UPDATES),
        )
    ):
        raise ValueError("probe changed frozen weights or work")
    arm["scores"].setdefault(group, {}).setdefault(seed, {})[label] = dict(
        navigation=matched._scores(study.rows, probes), doors=_door_counts(study.rows)
    )


def _evaluate(train: base.Study, arms: dict[str, Row], models: Models) -> None:
    for name in ARMS:
        for seed in SEEDS:
            model = models[name][seed]
            for mode, d in VIEWS:
                _probe(train, arms[name], seed, model, mode, d, familiar=False)
            if name == "anchored" and seed in ORIGINAL:
                for mode, d in recall.VIEWS:
                    _probe(train, arms[name], seed, model, mode, d, familiar=True)


def run() -> Row:
    started = monotonic()
    memory = ProcessRssSampler(interval_seconds=0.01)

    def guard() -> None:
        if (
            memory.sample() is None
            or memory.peak_bytes is None
            or memory.peak_bytes > base.MAX_RSS
            or monotonic() - started >= MAX_SECONDS
        ):
            raise RuntimeError("geometry resources exceeded or RSS unavailable")

    train, shifted, cap = base.Study(guard), base.Study(guard), base.Study(guard)
    policies: dict[int, ReturnGRU] = {}
    rich: dict[int, ExitVision] = {}
    models: Models = {name: {} for name in ARMS}
    arms: dict[str, Row] = {
        name: dict(fits={}, transfer={}, familiar={}, scores={}) for name in ARMS
    }
    report: Row = dict(
        status="incomplete",
        protocol=describe(),
        training=train.rows,
        stages=train.stages,
        shifted=shifted.rows,
        cap=cap.rows,
        rich={},
        arms=arms,
    )
    try:
        with memory:
            guard()
            if require_torch().get_num_threads() != 1:
                raise RuntimeError("set OMP_NUM_THREADS=MKL_NUM_THREADS=1 before launch")
            if (
                len(TRAIN),
                len(PROBES),
                len(SEEDS),
                len(VIEWS),
                sum(len(recall.schedule(*v)) for v in recall.VIEWS),
            ) != (4, 24, 36, 6, 400):
                raise ValueError("unexpected geometry schedule")
            data = prior._fit_vision(train, shifted, report, policies, rich, seeds=SEEDS)
            _fit(train, cap, report, data, rich, models)
            _evaluate(train, arms, models)
            guard()
        guard()
        report["status"] = "complete"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"[:512]
    report.update(
        train_work=asdict(train.work),
        shifted_work=asdict(shifted.work),
        cap_work=asdict(cap.work),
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
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.describe:
        print(json.dumps(describe(), indent=2))
        return 0
    with args.output.open("x", encoding="utf8", newline="\n") as output:
        report = run()
        body = json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
        if len(body.encode()) > MAX_REPORT:
            raise ValueError("geometry report exceeds fixed output budget")
        output.write(body)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
