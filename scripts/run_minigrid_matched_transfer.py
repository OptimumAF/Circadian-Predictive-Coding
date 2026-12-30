"""Compare equal-size policies on longer approaches, narrow passages and shifted exits."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic

from scripts import run_minigrid_key_balance as balance
from scripts import run_minigrid_recurrent_transfer as base
from scripts.run_minigrid_cue_reward import CUES
from scripts.run_minigrid_key_balance import Models, Row
from src.adapters.minigrid_return_gru import ReturnGRU, public_features
from src.core.minigrid_key_door import (
    MiniGridKeyDoorLayout,
    predefined_spacing_layouts,
    predefined_transfer_layouts,
)
from src.shared.process_memory import ProcessRssSampler
from src.shared.torch_runtime import require_torch

ARMS = ("gru_context", "association")
SEEDS = tuple(range(64, 76))
ROOMS = (*predefined_spacing_layouts()[-2:], *predefined_transfer_layouts())
CONDITIONS = (
    "reference",
    "seven",
    "nine",
    "alcove_five",
    "alcove_seven",
    "center",
    "left",
    "right",
)
PROBES = (
    *balance.PROBES[:8],
    *((CONDITIONS[i // 2], room, cue) for i, room in enumerate(ROOMS) for cue in CUES),
)
MAX_SECONDS = 300
MAX_REPORT = 3 * 1024**2


def describe() -> Row:
    common = balance.describe()
    return dict(
        study="R4.2-621",
        train=common["train"],
        demonstrations=common["demonstrations"],
        fit=common["fit"],
        both_arms=common["balanced"],
        parameters=5655,
        residual="Seven logits plus 4 times a 144 to 7 linear map of context x current features.",
        gru_context="First 12 coordinates of the previous GRU output.",
        association="Sum of the 12 earlier public features over time.",
        probes=[
            dict(
                group=group,
                context=room.context,
                cue=cue,
                swapped=room.swap_keys,
                approach=room.start_row - room.branch_row,
                branch=room.branch_row,
                narrow=room.narrow,
                exit_column=room.exit_column,
            )
            for group, room, cue in PROBES
        ],
        seeds=dict(model=SEEDS, train=17, probe_test=23),
        primary="Success and total return by condition. Positive last-step returns count.",
        limits=dict(
            resets=976,
            steps=15616,
            steps_per_episode=16,
            updates=9216,
            seconds=MAX_SECONDS,
            rss_bytes=base.MAX_RSS,
            report_bytes=MAX_REPORT,
        ),
    )


def _diagnose(trace: base.Trace, row: Row, room: MiniGridKeyDoorLayout) -> None:
    # Only after closure. Save lossless masks of the binary network inputs to
    # check whether distinct layouts actually looked different to the policy.
    balance._diagnose(trace, row, room)
    masks = [
        sum(int(bit) << i for i, bit in enumerate(public_features(obs))) for obs, _, _ in trace
    ]
    held = next((i for i, m in enumerate(masks) if m & (3 << 8)), None)
    aligned = False
    if held is not None:
        actions = row["actions"][: held + 1]
        aligned = actions[-1] in (0, 1) and (actions.count(1) - actions.count(0)) % 4 == 0
    row.update(feature_masks=masks, first_held=held, realigned=aligned)


def _scores(
    rows: list[Row], probes: tuple[tuple[str, MiniGridKeyDoorLayout, str], ...] = PROBES
) -> Row:
    if [(r["group"], r["context"], r["cue"]) for r in rows] != [
        (group, room.context, cue) for group, room, cue in probes
    ]:
        raise ValueError("unexpected probe sequence")
    results: Row = {}
    for group in dict.fromkeys(group for group, _, _ in probes):
        batch = [r for r in rows if r["group"] == group]
        pairs = list(zip(batch[::2], batch[1::2], strict=True))
        if any(
            (a["cue"], b["cue"]) != ("blue", "red") or a["swapped"] != b["swapped"]
            for a, b in pairs
        ):
            raise ValueError("unmatched cue pair")
        results[group] = dict(
            episodes=len(batch),
            successes=sum(r["total_return"] > 0 for r in batch),
            total_return=sum(r["total_return"] for r in batch),
            both_correct=sum(a["correct_on_time"] and b["correct_on_time"] for a, b in pairs),
            on_time=sum(r["on_time"] for r in batch),
            correct_on_time=sum(r["correct_on_time"] for r in batch),
            pickups=sum(r["held_key"] for r in batch),
            realigned=sum(r["realigned"] for r in batch),
            penalties=sum(r["total_return"] == -1 for r in batch),
            timeouts=sum(r["truncated"] and not r["terminated"] for r in batch),
        )
    return results


def _initialize(train: base.Study, models: Models, arms: dict[str, Row]) -> None:
    if len(balance.TRAIN) != 4 or len(PROBES) != 40 or len(SEEDS) != 12:
        raise ValueError("unexpected transfer schedule")
    for seed in SEEDS:
        for name in ARMS:
            train.guard()
            model = ReturnGRU(
                seed=seed, gru_context=name == "gru_context", association=name == "association"
            )
            models[name][seed] = model
            arms[name]["initial"][seed] = dict(
                parameters=model.parameter_count, weights=model.digest()
            )
            if model.parameter_count != 5655:
                raise ValueError("unexpected capacity")
        if arms["gru_context"]["initial"][seed] != arms["association"]["initial"][seed]:
            raise ValueError("unmatched initial weights")


def _probe(train: base.Study, model: ReturnGRU, name: str, seed: int, arm: Row) -> None:
    study = base.Study(train.guard)
    study.stages.extend(train.stages)
    # Each arm and seed has its own episode IDs and work ledger.
    record: Row = dict(episodes=study.rows)
    arm["probes"][seed] = record
    try:
        for group, room, cue in PROBES:
            trace = study.play(room, cue, "recurrent", group, model)
            _diagnose(trace, study.rows[-1], room)
    finally:
        record["work"] = asdict(study.work)
    balance._check_work(study, 40, training=False)
    if (
        model.digest() != train.stages[-1]["fits"][name][seed]["weights"]
        or not model.updates_attempted == model.updates == base.UPDATES
    ):
        raise ValueError("probe changed frozen policy")
    arm["scores"][seed] = _scores(study.rows)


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
            raise RuntimeError("matched transfer exceeded resources or RSS unavailable")

    train = base.Study(guard)
    models: Models = {name: {} for name in ARMS}
    arms: dict[str, Row] = {name: dict(initial={}, probes={}, scores={}) for name in ARMS}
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
                for seed, model in models[name].items():
                    _probe(train, model, name, seed, arms[name])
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
            raise ValueError("matched transfer report exceeds fixed output budget")
        output.write(body)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
