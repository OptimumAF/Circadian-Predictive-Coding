"""Matched key-spacing curricula with ordinary GRU inference on every native step."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic
from typing import Any

from scripts import run_minigrid_recurrent_transfer as base
from scripts.run_minigrid_cue_reward import CUES, MAX_STEPS
from src.adapters.minigrid_return_gru import ReturnGRU, public_features
from src.core.minigrid_key_door import (
    MiniGridKeyDoorLayout,
    predefined_distinct_probe_layouts,
    predefined_layouts,
    predefined_probe_layouts,
    predefined_spacing_layouts,
)
from src.shared.process_memory import ProcessRssSampler
from src.shared.torch_runtime import require_torch

ARMS = ("control", "varied")
SEEDS = (61, 62, 63)
MAX_SECONDS = 180
MAX_REPORT = 512 * 1024
RESETS_PER_ARM = 64
Row = dict[str, Any]


def describe() -> Row:
    short, long, middle, far, swapped = predefined_spacing_layouts()
    return dict(
        study="R4.2-611",
        curricula={
            name: ["A", "B", "C_train", room.context]
            for name, room in zip(ARMS, (short, long), strict=True)
        },
        spacing=[
            dict(asdict(room), start_row=room.start_row)
            for room in (short, long, middle, far, swapped)
        ],
        train="Both cues, genuine then behavior-only flipped, once per arm. Cumulative replay.",
        fit=base.describe()["fit"],
        probes="A/B/C_train, E, F, middle, far and far swapped, both cues. Greedy GRU every step.",
        seeds=dict(model=SEEDS, train=17, probe_test=23),
        limits=dict(
            resets=128,
            steps=2048,
            steps_per_episode=MAX_STEPS,
            updates=2304,
            seconds=MAX_SECONDS,
            rss_bytes=base.MAX_RSS,
            report_bytes=MAX_REPORT,
        ),
    )


def _probes() -> list[tuple[str, MiniGridKeyDoorLayout, str]]:
    _, _, middle, far, swapped = predefined_spacing_layouts()
    return [
        *(("familiar", room, cue) for room in predefined_layouts()[:3] for cue in CUES),
        *(
            ("visual", room, cue)
            for room, cue in zip(predefined_probe_layouts(), CUES, strict=True)
        ),
        *(
            ("three", room, cue)
            for room, cue in zip(predefined_distinct_probe_layouts(), CUES, strict=True)
        ),
        *(("three", middle, cue) for cue in CUES),
        *(("five", room, cue) for room in (far, swapped) for cue in CUES),
    ]


def _diagnose(trace: base.Trace, row: Row) -> None:
    # These reads happen only after the episode has closed. No branch detector
    # or action override sits between the model and the environment.
    frames = [public_features(frame) for frame, _, _ in trace]
    branch = next((i for i, f in enumerate(frames) if any(f[2:4]) and any(f[4:6])), None)
    turn = next((i for i, (_, a, _) in enumerate(trace) if a in (0, 1)), None)
    row.update(
        branch_index=branch,
        first_turn=turn,
        early_turn=turn is not None and (branch is None or turn < branch),
        on_time=branch is not None and turn == branch,
        held_key=any(any(f[8:10]) for f in frames),
    )


def _summary(rows: list[Row]) -> Row:
    scores: Row = {}
    for group, size in (("familiar", 6), ("visual", 2), ("three", 4), ("five", 4)):
        batch = [r for r in rows if r["group"] == group]
        if len(batch) != size:
            raise ValueError("incomplete probe group")
        scores[group] = dict(
            episodes=size,
            successes=sum(r["total_return"] > 0 for r in batch),
            total_return=sum(r["total_return"] for r in batch),
            on_time=sum(r["on_time"] for r in batch),
            early_turns=sum(r["early_turn"] for r in batch),
            pickups=sum(r["held_key"] for r in batch),
        )
    return scores


def _fit(study: base.Study, models: dict[int, ReturnGRU], last: MiniGridKeyDoorLayout) -> None:
    train: list[base.Trace] = []
    for room in (*predefined_layouts()[:3], last):
        stage: Row = {"context": room.context, "fits": {}}
        study.stages.append(stage)
        for cue in CUES:
            for behavior in ("teacher", "flipped_teacher"):
                trace = study.play(room, cue, behavior, "train")
                reward = study.rows[-1]["total_return"]
                if not (reward > 0 if behavior == "teacher" else reward == -1):
                    raise ValueError("unqualified demonstration")
                train.append(trace)
        for seed, model in models.items():
            study.guard()
            result = model.fit(tuple(train), study.guard)
            stage["fits"][seed] = dict(result, weights=model.digest())
            if (
                result["updates"] != 96
                or result["transitions"] != sum(map(len, train))
                or model.updates != 96 * len(study.stages)
                or model.updates_attempted != model.updates
            ):
                raise ValueError("unexpected training work")


def _check_pair(arms: dict[str, Row]) -> None:
    control, varied = (arms[name] for name in ARMS)
    if (
        control["initial_weights"] != varied["initial_weights"]
        or control["stages"][:3] != varied["stages"][:3]
    ):
        raise ValueError("paired fits diverged before the intervention")
    for i, (a, b) in enumerate(zip(control["episodes"], varied["episodes"], strict=True)):
        if (
            a["role"] != "train"
            or b["role"] != "train"
            or a["rewards"] != b["rewards"]
            or a["environment_steps"] != b["environment_steps"]
            or (i < 12 and a != b)
        ):
            raise ValueError("training traces or exposure budgets are unmatched")


def _evaluate(study: base.Study, models: dict[int, ReturnGRU], arm: Row) -> None:
    for seed, model in models.items():
        start = len(study.rows)
        for group, room, cue in _probes():
            if len(study.rows) >= RESETS_PER_ARM:
                raise ValueError("probe reset limit exhausted")
            index = len(study.rows)
            try:
                trace = study.play(room, cue, "recurrent", group, model)
            finally:
                if len(study.rows) > index:
                    study.rows[-1]["model_seed"] = seed
            _diagnose(trace, study.rows[-1])
        if model.digest() != study.stages[-1]["fits"][seed]["weights"]:
            raise ValueError("probe changed frozen policy")
        arm["scores"][seed] = _summary(study.rows[start:])
    w = study.work
    if not (
        w.resets_attempted == w.resets_returned == w.closes_confirmed == RESETS_PER_ARM
        and w.steps_attempted == w.steps_returned == w.teacher_calls + w.policy_calls
        and all(m.updates_attempted == m.updates == base.UPDATES for m in models.values())
    ):
        raise ValueError("incomplete native or optimizer work")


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
            raise RuntimeError("spacing study exceeded resources or RSS unavailable")

    studies = {name: base.Study(guard) for name in ARMS}
    arms: dict[str, Row] = {
        name: dict(stages=s.stages, episodes=s.rows, scores={}) for name, s in studies.items()
    }
    models: dict[str, dict[int, ReturnGRU]] = {name: {} for name in ARMS}
    report: Row = dict(status="incomplete", protocol=describe(), arms=arms)
    try:
        with memory:
            guard()
            if require_torch().get_num_threads() != 1:
                raise RuntimeError("set OMP_NUM_THREADS=MKL_NUM_THREADS=1 before launch")
            for name, last in zip(ARMS, predefined_spacing_layouts()[:2], strict=True):
                for seed in SEEDS:
                    guard()
                    models[name][seed] = ReturnGRU(seed=seed)
                arms[name]["initial_weights"] = {s: m.digest() for s, m in models[name].items()}
                _fit(studies[name], models[name], last)
            _check_pair(arms)
            for name in ARMS:
                _evaluate(studies[name], models[name], arms[name])
            guard()
        guard()
        report["status"] = "complete"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"[:512]
    for name, study in studies.items():
        arms[name]["work"] = asdict(study.work)
        arms[name]["updates"] = sum(m.updates for m in models[name].values())
        arms[name]["updates_attempted"] = sum(m.updates_attempted for m in models[name].values())
    report.update(
        elapsed_seconds=monotonic() - started,
        process_rss=asdict(memory.snapshot()) if memory.peak_bytes is not None else None,
    )
    if report["status"] == "complete" and report["elapsed_seconds"] >= MAX_SECONDS:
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
        body = json.dumps(report, allow_nan=False, indent=2) + "\n"
        if len(body.encode("utf8")) > MAX_REPORT:
            raise ValueError("spacing report exceeds fixed output budget")
        output.write(body)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
