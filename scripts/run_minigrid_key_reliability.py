"""Measure paired cue choice across GRU initializations with and without learned associations."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic

from scripts import run_minigrid_key_balance as balance
from scripts import run_minigrid_recurrent_transfer as base
from scripts.run_minigrid_key_balance import Models, Row
from src.adapters.minigrid_return_gru import ReturnGRU
from src.shared.process_memory import ProcessRssSampler
from src.shared.torch_runtime import require_torch

ARMS = ("balanced", "association")
HISTORICAL = (61, 62, 63)
FRESH = tuple(range(64, 76))
SEEDS = HISTORICAL + FRESH
SWAPPED = ("middle_probe", "far_swapped_probe", "six_swapped_probe")
DELAYED = (*SWAPPED, "F", "far_probe", "six_probe")
MAX_SECONDS = 300
MAX_REPORT = 2 * 1024**2


def describe() -> Row:
    common = balance.describe()
    return dict(
        study="R4.2-618",
        train=common["train"],
        demonstrations=common["demonstrations"],
        fit=common["fit"],
        both_arms=common["balanced"],
        balanced=common["policy"],
        association="Add 4 times a learned linear map of earlier feature sum x current frame to logits.",
        probes=common["probes"],
        primary="Fresh seed-room pairs with both cues correct on time in swapped three, five and six.",
        retention="Fresh first turns on time in both key orders at three, five and six.",
        seeds=dict(historical=HISTORICAL, fresh=FRESH, train=17, probe_test=23),
        limits=dict(
            resets=616,
            steps=9856,
            steps_per_episode=16,
            updates=11520,
            seconds=MAX_SECONDS,
            rss_bytes=base.MAX_RSS,
            report_bytes=MAX_REPORT,
        ),
    )


def _summarize(scores: dict[int, Row], seeds: tuple[int, ...]) -> Row:
    pairs = [scores[s][room] for s in seeds for room in SWAPPED]
    delayed = [scores[s][room] for s in seeds for room in DELAYED]
    return dict(
        seed_rooms=len(pairs),
        both_correct=sum(p["correct_on_time"] == 2 for p in pairs),
        perfect_swapped_seeds=[
            s for s in seeds if all(scores[s][room]["correct_on_time"] == 2 for room in SWAPPED)
        ],
        correct_swapped=sum(p["correct_on_time"] for p in pairs),
        delayed_episodes=len(delayed) * 2,
        on_time=sum(p["on_time"] for p in delayed),
        successes=sum(p["successes"] for s in seeds for p in scores[s].values()),
        total_return=sum(p["total_return"] for s in seeds for p in scores[s].values()),
    )


def _initialize(train: base.Study, models: Models, arms: dict[str, Row]) -> None:
    if (len(balance.TRAIN), len(balance.PROBES), len(SEEDS), len(set(SEEDS))) != (4, 20, 15, 15):
        raise ValueError("unexpected study schedule")
    for seed in SEEDS:
        for name in ARMS:
            train.guard()
            model = ReturnGRU(seed=seed, association=name == "association")
            models[name][seed] = model
            arms[name]["initial"][seed] = dict(
                parameters=model.parameter_count,
                shared=model.shared_digest(),
                weights=model.digest(),
            )
        if models["balanced"][seed].shared_digest() != models["association"][seed].shared_digest():
            raise ValueError("unmatched initial GRU or head")


def _probe(train: base.Study, policies: dict[int, ReturnGRU], arm: Row, name: str) -> None:
    # Each block uses the same 60-episode budget and receipt checks as the earlier study.
    # The block number and arm scope the episode IDs.
    for offset in range(0, len(SEEDS), 3):
        seeds = SEEDS[offset : offset + 3]
        study = base.Study(train.guard)
        study.stages.extend(train.stages)
        block: Row = dict(seeds=seeds, episodes=study.rows, scores={})
        arm["blocks"].append(block)
        try:
            balance._evaluate(
                study, {s: policies[s] for s in seeds}, block, train.stages[-1]["fits"][name]
            )
        finally:
            block["work"] = asdict(study.work)
            arm["scores"].update(block.pop("scores"))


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
            raise RuntimeError("reliability study exceeded resources or RSS unavailable")

    train = base.Study(guard)
    models: Models = {name: {} for name in ARMS}
    arms: dict[str, Row] = {name: dict(initial={}, blocks=[], scores={}) for name in ARMS}
    report: Row = dict(
        status="incomplete",
        protocol=describe(),
        arms=arms,
        training=train.rows,
        stages=train.stages,
    )
    try:
        with memory:
            guard()
            if require_torch().get_num_threads() != 1:
                raise RuntimeError("set OMP_NUM_THREADS=MKL_NUM_THREADS=1 before launch")
            _initialize(train, models, arms)
            balance._train(train, models, balanced_arms=ARMS)
            for name in ARMS:
                _probe(train, models[name], arms[name], name)
            for arm in arms.values():
                arm["historical"] = _summarize(arm["scores"], HISTORICAL)
                arm["fresh"] = _summarize(arm["scores"], FRESH)
            guard()
        guard()
        report["status"] = "complete"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"[:512]
    for name, arm in arms.items():
        arm["updates"] = sum(m.updates for m in models[name].values())
        arm["updates_attempted"] = sum(m.updates_attempted for m in models[name].values())
    report.update(
        train_work=asdict(train.work),
        elapsed_seconds=monotonic() - started,
        process_rss=asdict(memory.snapshot()) if memory.peak_bytes is not None else None,
    )
    if report["status"] == "complete" and report["elapsed_seconds"] >= MAX_SECONDS:
        report.update(status="incomplete", reason="terminal time budget exceeded")
    if report["status"] != "complete":
        for arm in arms.values():
            for key in ("scores", "historical", "fresh"):
                arm.pop(key, None)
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
        body = json.dumps(report, allow_nan=False, indent=2) + "\n"
        if len(body.encode("utf8")) > MAX_REPORT:
            raise ValueError("reliability report exceeds fixed output budget")
        output.write(body)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
