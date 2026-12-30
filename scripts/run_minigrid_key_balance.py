"""Compare matched GRUs with and without TRAIN-only whole-sequence color exchange."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic
from typing import Any

from scripts import run_minigrid_recurrent_transfer as base
from scripts import run_minigrid_spacing as spacing
from scripts.run_minigrid_cue_reward import CUES, MAX_STEPS
from src.adapters.minigrid_return_gru import ReturnGRU
from src.core.minigrid_key_door import (
    MiniGridKeyDoorLayout,
    predefined_color_probe_layouts,
    predefined_layouts,
    predefined_spacing_layouts,
)
from src.shared.process_memory import ProcessRssSampler
from src.shared.torch_runtime import require_torch

ARMS = ("control", "balanced")
SEEDS = (61, 62, 63)
TRAIN = (*predefined_layouts()[:3], predefined_spacing_layouts()[1])
PROBES = (
    *spacing._probes(),
    *(("six", room, cue) for room in predefined_color_probe_layouts() for cue in CUES),
)
MAX_SECONDS = 180
MAX_REPORT = 512 * 1024
Row = dict[str, Any]
Models = dict[str, dict[int, ReturnGRU]]


def describe() -> Row:
    return dict(
        study="R4.2-615",
        train=[r.context for r in TRAIN],
        demonstrations="Shared blue then red, genuine then behavior-only flipped.",
        fit=base.describe()["fit"],
        control="96 ordinary updates",
        balanced="48 pairs of ordinary then globally color-exchanged updates",
        policy=base.describe()["policy"],
        probes=[
            (group, r.context, cue, r.start_row - r.branch_row, r.swap_keys)
            for group, r, cue in PROBES
        ],
        primary="First turn toward matching key at the branch, swapped three and five.",
        retention="First turn at the branch, both orders at three and five.",
        seeds=dict(model=SEEDS, train=17, probe_test=23),
        limits=dict(
            resets=136,
            steps=136 * MAX_STEPS,
            steps_per_episode=MAX_STEPS,
            updates=2304,
            seconds=MAX_SECONDS,
            rss_bytes=base.MAX_RSS,
            report_bytes=MAX_REPORT,
        ),
    )


def _check_work(study: base.Study, resets: int, *, training: bool) -> None:
    w = study.work
    calls = w.teacher_calls if training else w.policy_calls
    if not (
        w.resets_attempted == w.resets_returned == w.closes_confirmed == resets
        and w.steps_attempted == w.steps_returned == w.teacher_calls + w.policy_calls == calls
        and 0 < calls <= resets * MAX_STEPS
    ):
        raise ValueError("incomplete native work")


def _train(
    study: base.Study, models: Models, *, balanced_arms: tuple[str, ...] = ("balanced",)
) -> tuple[base.Trace, ...]:
    data: list[base.Trace] = []
    for room in TRAIN:
        stage: Row = dict(context=room.context, fits={})
        study.stages.append(stage)
        for cue in CUES:
            for behavior in ("teacher", "flipped_teacher"):
                trace = study.play(room, cue, behavior, "train")
                reward = study.rows[-1]["total_return"]
                if not (reward > 0 if behavior == "teacher" else reward == -1):
                    raise ValueError("unqualified demonstration")
                data.append(trace)
        batch = tuple(data)
        for name, policies in models.items():
            fits = stage["fits"][name] = {}
            for seed, model in policies.items():
                study.guard()
                result = model.fit(batch, study.guard, balance_colors=name in balanced_arms)
                fits[seed] = dict(result, weights=model.digest())
                if not (
                    result["updates"] == 96
                    and result["transitions"] == sum(map(len, batch))
                    and model.updates == model.updates_attempted == 96 * len(study.stages)
                ):
                    raise ValueError("training work differs from matched schedule")
    _check_work(study, 16, training=True)
    return tuple(data)


def _diagnose(trace: base.Trace, row: Row, room: MiniGridKeyDoorLayout) -> None:
    # The environment is already closed. Native actions 0 and 1 turn left and right.
    spacing._diagnose(trace, row)
    index = row["first_turn"]
    action = None if index is None else trace[index][1]
    target = int((row["cue"] == "red") ^ room.swap_keys)
    row.update(
        swapped=room.swap_keys,
        first_direction=action,
        target=target,
        correct_on_time=row["on_time"] and action == target,
    )


def _summary(rows: list[Row]) -> Row:
    expected = [(group, room.context, cue) for group, room, cue in PROBES]
    if [(r["group"], r["context"], r["cue"]) for r in rows] != expected:
        raise ValueError("incomplete or reordered probe schedule")
    result: Row = {}
    for i in range(0, len(rows), 2):
        pair = rows[i : i + 2]
        # E and F use distinct context names for the two cues.
        name = pair[0]["context"].removesuffix("-blue")
        if pair[1]["context"].removesuffix("-red") != name or name in result:
            raise ValueError("unmatched cue pair")
        result[name] = dict(
            on_time=sum(r["on_time"] for r in pair),
            correct_on_time=sum(r["correct_on_time"] for r in pair),
            successes=sum(r["total_return"] > 0 for r in pair),
            total_return=sum(r["total_return"] for r in pair),
            wrong_keys=sum(r["total_return"] == -1 for r in pair),
            timeouts=sum(r["truncated"] and not r["terminated"] for r in pair),
        )
    return result


def _evaluate(
    study: base.Study, policies: dict[int, ReturnGRU], arm: Row, frozen: dict[int, Row]
) -> None:
    for seed, model in policies.items():
        start = len(study.rows)
        for group, room, cue in PROBES:
            before = len(study.rows)
            try:
                trace = study.play(room, cue, "recurrent", group, model)
            finally:
                if len(study.rows) > before:
                    study.rows[-1]["model_seed"] = seed
            _diagnose(trace, study.rows[-1], room)
        if model.digest() != frozen[seed]["weights"] or not (
            model.updates_attempted == model.updates == base.UPDATES
        ):
            raise ValueError("probe changed frozen policy")
        arm["scores"][seed] = _summary(study.rows[start:])
    _check_work(study, 60, training=False)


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
            raise RuntimeError("key balance study exceeded resources or RSS unavailable")

    train = base.Study(guard)
    studies = {name: base.Study(guard) for name in ARMS}
    arms: dict[str, Row] = {name: dict(episodes=s.rows, scores={}) for name, s in studies.items()}
    models: Models = {name: {} for name in ARMS}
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
            if len(TRAIN) != 4 or len(PROBES) != 20 or len(SEEDS) != 3:
                raise ValueError("unexpected experiment schedule")
            for name in ARMS:
                for seed in SEEDS:
                    guard()
                    models[name][seed] = ReturnGRU(seed=seed)
                arms[name]["initial_weights"] = {s: m.digest() for s, m in models[name].items()}
            if arms["control"]["initial_weights"] != arms["balanced"]["initial_weights"]:
                raise ValueError("unmatched initial weights")
            _train(train, models)
            for name in ARMS:
                studies[name].stages.extend(train.stages)
                _evaluate(studies[name], models[name], arms[name], train.stages[-1]["fits"][name])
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
        train_work=asdict(train.work),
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
            raise ValueError("key balance report exceeds fixed output budget")
        output.write(body)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
