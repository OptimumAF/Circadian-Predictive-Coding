"""Measure recurrent reward learning after A-only demonstrations on a recurring stream."""

import argparse
from collections.abc import Callable
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic

import numpy as np

from scripts import run_minigrid_recurrent_transfer as base
from scripts.minigrid_color_source import validate_sources
from scripts.run_minigrid_cue_reward import CUES, STAGE_ORDER
from scripts.run_minigrid_recurrent_transfer import Row, Study, Trace
from src.adapters.minigrid_on_policy import OnPolicyGRU
from src.adapters.minigrid_return_gru import ReturnGRU
from src.adapters.minigrid_reward_collection import (
    MiniGridRewardCollectionFailed,
    collect_minigrid_reward_episode,
)
from src.core.minigrid_key_door import (
    MiniGridKeyDoorLayout,
    predefined_distinct_probe_layouts,
    predefined_layouts,
    predefined_probe_layouts,
)
from src.shared.process_memory import ProcessRssSampler
from src.shared.torch_runtime import require_torch

SEEDS = (76, 77, 78, 79)
COLOR_SEEDS = (80, 81, 82, 83)
HISTORY_SEEDS = (84, 85, 86, 87)
HISTORIES = ("gru_context", "association")
WARMUPS = ("ordinary", "exchanged")
ARMS = ("frozen", "reinforce")
PER_STAGE = 16
MAX_REPORT = 8 * 1024**2
MAX_SECONDS = 600
Guard = Callable[[], None]


def describe(*, color_exchange: bool = False, matched_history: bool = False) -> Row:
    if type(matched_history) is not bool or (matched_history and color_exchange):
        raise ValueError("expected one boolean study selection")
    if type(color_exchange) is not bool:
        raise ValueError("color_exchange must be boolean")
    info: Row = dict(
        study="R4.2-705",
        warm="A only, blue then red each true and flipped teacher, #605 96 Adam updates",
        models=SEEDS,
        arms=ARMS,
        parameters=4647,
        stages=[predefined_layouts()[i].context for i in STAGE_ORDER],
        train="16 episodes per stage, alternate blue/red, seed 17, full softmax",
        draws="PCG64([705, model seed, stage 1..4, episode 0..15]), paired across arms",
        update="one SGD step per episode, gamma^t G_t, gamma .95, lr 0 vs .05, no baseline",
        probe_test="greedy seed 23, A/B/C_train before and after stages, final E/F only",
        limits=dict(
            resets=788,
            steps=12608,
            steps_per_episode=16,
            warm_updates=384,
            reward_steps=512,
            seconds=MAX_SECONDS,
            rss_bytes=base.MAX_RSS,
            report_bytes=MAX_REPORT,
        ),
    )

    if color_exchange:
        info.update(
            study="R4.2-713",
            models=COLOR_SEEDS,
            warmups={
                "ordinary": "96 ordinary batches",
                "exchanged": "48 pairs of ordinary and globally relabeled A batches",
            },
            primary="B and C_train successes and returns before and after their own stage",
            exposure="Each warm fit uses 96 x 32 real positions. Exchange only during warm fit.",
        )
    if matched_history or color_exchange:
        info["limits"].update(resets=1572, steps=25152, warm_updates=768, reward_steps=1024)
    if matched_history:
        info.update(
            study="R4.2-733",
            models=HISTORY_SEEDS,
            histories={
                "gru_context": "12 previous GRU units times current features",
                "association": "12 extra running totals of earlier features times current features",
            },
            parameters=5655,
            exposure="Both histories alternate original and validated exchanged A demonstrations, 48 pairs of updates.",
            primary="Seeds solving both cues in both A and C_train after A return, per history and update arm",
        )
    return info


def _collect(model: OnPolicyGRU, room: MiniGridKeyDoorLayout, row: Row, guard: Guard) -> None:
    """Keep the sampled action law and work prefix even on a failed collection."""
    seed = [705, row["seed"], row["stage"], row["index"]]
    try:
        result = collect_minigrid_reward_episode(
            model,
            room,
            row["cue"],
            episode_id=row["episode_id"],
            sampler=np.random.Generator(np.random.PCG64(seed)),
            check_boundary=guard,
        )
    except MiniGridRewardCollectionFailed as error:
        _record(row, error.report)
        raise
    _record(row, result)
    episode = result["episode"]
    if (
        result["status"] != "complete"
        or result["state_unchanged"] is not True
        or result["sampler_binding_preserved"] is not True
        or episode.episode_id != row["episode_id"]
        or episode.context != room.context
        or episode.role != "train"
        or row["work"]["failure_work_may_be_unobserved"]
        or row["work"]["sampling_draws"] != len(episode.transitions)
        or row["work"]["environment_constructions_returned"] != 1
        or row["work"]["close_calls_returned"] != 1
        or row["work"]["environment_steps_returned"] != len(episode.transitions)
        or row["work"]["prediction_calls_returned"] != len(episode.transitions)
        or not row["closed"]
        or not (row["terminated"] or row["truncated"])
    ):
        raise ValueError("invalid sampled TRAIN receipt")
    guard()
    row["update"] = model.update(episode, result["behavior_state"], guard)
    row["weights_after"] = model.digest()


def _record(row: Row, result: Row) -> None:
    row.update(
        work=result["work"],
        collection=result["status"],
        close_error=result["close_error"],
        readback_error=result["readback_error"],
    )
    native = result["environment"]
    if isinstance(native, dict):
        for key in ("closed", "terminated", "truncated", "total_return"):
            row[key] = native.get(key)
        if result["status"] == "complete":
            row["rewards"] = [t["reward"] for t in native["transitions"]]
        else:
            # Malformed native readbacks cannot replace the collector's failure counts.
            row.pop("total_return", None)
            for flag in ("closed", "terminated", "truncated"):
                if type(row[flag]) is not bool:
                    row[flag] = None
    for key, field in (
        ("uniform", "uniforms"),
        ("probabilities", "probabilities"),
        ("action", "actions"),
    ):
        row[field] = [p[key] for p in result["predictions"]]


def _probe(study: Study, model: OnPolicyGRU, stage: int) -> None:
    old = model.snapshot_state()
    current = STAGE_ORDER[stage - 1] if stage else None
    for index, room in enumerate(predefined_layouts()[:3]):
        group = (
            "initial"
            if not stage
            else "current"
            if index == current
            else "old"
            if index in STAGE_ORDER[:stage]
            else "unseen"
        )
        for cue in CUES:
            study.play(room, cue, "recurrent", group, model)
    if stage == len(STAGE_ORDER):
        for group, rooms in (
            ("E", predefined_probe_layouts()),
            ("F", predefined_distinct_probe_layouts()),
        ):
            for room, cue in zip(rooms, CUES, strict=True):
                study.play(room, cue, "recurrent", group, model)
    if model.snapshot_state() != old:
        raise ValueError("evaluation changed policy state")


def _arm(seed: int, name: str, model: OnPolicyGRU, record: Row, guard: Guard) -> None:
    probes = Study(guard)
    initial = model.digest()
    condition = record.get("history", record.get("warmup"))
    tag = f"{condition}-" if condition else ""
    train: list[Row] = []
    record.update(initial=initial, train=train, probes=probes.rows)
    try:
        _probe(probes, model, 0)
        for stage, index in enumerate(STAGE_ORDER, 1):
            room = predefined_layouts()[index]
            for i in range(PER_STAGE):
                row = dict(
                    seed=seed,
                    episode_id=f"pg-{seed}-{tag}{name}-{stage}-{i}",
                    index=i,
                    stage=stage,
                    context=room.context,
                    cue=CUES[i % 2],
                    role="train",
                    weights_before=model.digest(),
                )
                train.append(row)
                _collect(model, room, row, guard)
                if (
                    model.updates_attempted != len(train)
                    or model.updates != len(train)
                    or (name == "frozen" and model.digest() != initial)
                ):
                    raise ValueError("unexpected reward work or control drift")
            probes.stages.append(dict(room=room.context))
            _probe(probes, model, stage)
        w = probes.work
        if not (
            len(train) == 64
            and w.resets_attempted == w.resets_returned == w.closes_confirmed == 34
            and w.steps_attempted == w.steps_returned == w.policy_calls
            and not w.teacher_calls
        ):
            raise ValueError("incomplete TRAIN or evaluation")
    finally:
        record.update(
            probe_work=asdict(probes.work),
            updates=model.updates,
            updates_attempted=model.updates_attempted,
        )


def _conditions(protocol: Row) -> tuple[str | None, ...]:
    if "histories" in protocol:
        return HISTORIES
    return WARMUPS if "warmups" in protocol else (None,)


def _execute(report: Row, demos: tuple[Trace, ...], guard: Guard) -> None:
    protocol = report["protocol"]
    conditions = _conditions(protocol)
    for seed in protocol["models"]:
        initial = None
        for condition in conditions:
            guard()
            if condition in HISTORIES:
                warm = ReturnGRU(
                    seed=seed,
                    association=condition == "association",
                    gru_context=condition == "gru_context",
                )
            else:
                warm = ReturnGRU(seed=seed)
            if initial is not None and warm.digest() != initial:
                raise ValueError("paired initial weights differ")
            initial = warm.digest()
            _fit_and_evaluate(report, demos, guard, seed, warm, condition)


def _fit_and_evaluate(
    report: Row,
    demos: tuple[Trace, ...],
    guard: Guard,
    seed: int,
    warm: ReturnGRU,
    condition: str | None,
) -> None:
    record: Row = dict(seed=seed, initial=warm.digest(), arms={})
    if condition is not None:
        record["history" if condition in HISTORIES else "warmup"] = condition
    report["runs"].append(record)
    try:
        record["fit"] = (
            warm.fit(demos, guard, balance_colors=True)
            if condition == "exchanged" or condition in HISTORIES
            else warm.fit(demos, guard)
        )
    finally:
        record.update(warm_updates=warm.updates, warm_attempted=warm.updates_attempted)
    record["warm"] = warm.digest()
    if (
        warm.parameter_count != report["protocol"]["parameters"]
        or warm.updates != 96
        or warm.updates_attempted != 96
        or record["fit"]["transitions"] != sum(map(len, demos))
    ):
        raise ValueError("unexpected demonstration fit")
    for name in ARMS:
        model = (
            OnPolicyGRU(warm, learn=name == "reinforce", history=condition)
            if condition in HISTORIES
            else OnPolicyGRU(warm, learn=name == "reinforce")
        )
        if model.digest() != record["warm"]:
            raise ValueError("reward fork changed warm weights")
        arm: Row = {}
        if condition is not None:
            arm["history" if condition in HISTORIES else "warmup"] = condition
        record["arms"][name] = arm
        _arm(seed, name, model, arm, guard)
        if warm.digest() != record["warm"]:
            raise ValueError("reward work changed warm source")


def _scores(runs: list[Row]) -> Row:
    def summarize(rows: list[Row]) -> Row:
        values = [r["total_return"] for r in rows]
        return dict(
            episodes=len(values),
            successes=sum(v > 0 for v in values),
            penalties=sum(v < 0 for v in values),
            total_return=sum(values),
        )

    scores: Row = {}
    for name in ARMS:
        probes = [row for run in runs for row in run["arms"][name]["probes"]]
        train = [row for run in runs for row in run["arms"][name]["train"]]
        scores[name] = dict(
            probes={
                g: summarize([r for r in probes if r["group"] == g])
                for g in ("initial", "current", "old", "unseen", "E", "F")
            },
            train=[summarize([r for r in train if r["stage"] == s]) for s in range(1, 5)],
        )
    return scores


def _history_scores(runs: list[Row]) -> Row:
    """Score only closed greedy episodes after all fitting and reward updates."""
    scores: Row = {}
    for history in HISTORIES:
        paired = [r for r in runs if r["history"] == history]
        if tuple(r["seed"] for r in paired) != HISTORY_SEEDS:
            raise ValueError("incomplete history pairing")
        scores[history] = _scores(paired)
        for name in ARMS:
            solved = []
            for run in paired:
                probes = run["arms"][name]["probes"]
                final = [r for r in probes if r["stage"] == 4 and r["context"] in ("A", "C_train")]
                if [(r["context"], r["cue"]) for r in final] != [
                    (c, q) for c in ("A", "C_train") for q in CUES
                ] or any(r["role"] != "probe_test" or r["closed"] is not True for r in final):
                    raise ValueError("invalid history endpoint")
                if all(r["total_return"] > 0 for r in final):
                    solved.append(run["seed"])
            scores[history][name]["joint_return_seeds"] = solved
    return scores


def run(*, color_exchange: bool = False, matched_history: bool = False) -> Row:
    started = monotonic()
    memory = ProcessRssSampler(interval_seconds=0.01)

    def guard() -> None:
        if (
            memory.sample() is None
            or memory.peak_bytes is None
            or memory.peak_bytes > base.MAX_RSS
            or monotonic() - started >= MAX_SECONDS
        ):
            raise RuntimeError("resource limit or unavailable RSS")

    warm = Study(guard)
    report: Row = dict(
        protocol=describe(color_exchange=color_exchange, matched_history=matched_history),
        status="incomplete",
        demos=warm.rows,
        runs=[],
    )
    try:
        with memory:
            guard()
            if require_torch().get_num_threads() != 1:
                raise RuntimeError("require a single CPU thread")
            demos = tuple(
                warm.play(predefined_layouts()[0], cue, teacher, "train")
                for cue in CUES
                for teacher in ("teacher", "flipped_teacher")
            )
            w = warm.work
            if not (
                w.resets_attempted == w.resets_returned == w.closes_confirmed == 4
                and w.teacher_calls == w.steps_attempted == w.steps_returned
                and not w.policy_calls
            ):
                raise ValueError("incomplete demonstration work")
            if color_exchange or matched_history:
                report["sources"] = validate_sources(warm.rows, demos)
            _execute(report, demos, guard)
            if matched_history:
                scores = _history_scores(report["runs"])
            elif color_exchange:
                scores = {
                    condition: _scores([r for r in report["runs"] if r["warmup"] == condition])
                    for condition in WARMUPS
                }
            else:
                scores = _scores(report["runs"])
            guard()
        guard()
        report.update(status="complete", scores=scores)
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"[:512]
    report.update(
        demo_work=asdict(warm.work),
        elapsed_seconds=monotonic() - started,
        process_rss=asdict(memory.snapshot()) if memory.start_bytes is not None else None,
    )
    if report["status"] == "complete" and report["elapsed_seconds"] >= MAX_SECONDS:
        report.pop("scores")
        report.update(status="incomplete", reason="terminal time limit exceeded")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    selected = parser.add_mutually_exclusive_group(required=True)
    selected.add_argument("--describe", action="store_true")
    selected.add_argument("--output", type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument(
        "--matched-history",
        action="store_true",
        help="Compare equal-size histories with validated TRAIN color exchange (#733)",
    )
    variant.add_argument(
        "--color-exchange",
        action="store_true",
        help="Cross TRAIN color exchange with reward updates (#713)",
    )
    args = parser.parse_args(argv)
    if args.describe:
        print(
            json.dumps(
                describe(color_exchange=args.color_exchange, matched_history=args.matched_history),
                indent=2,
            )
        )
        return 0
    with args.output.open("xb") as stream:
        report = run(color_exchange=args.color_exchange, matched_history=args.matched_history)
        raw = (json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n").encode()
        if len(raw) > MAX_REPORT:
            raise ValueError("report exceeds output limit")
        stream.write(raw)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
