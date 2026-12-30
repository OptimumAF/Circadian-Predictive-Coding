"""Test public side-door features on frozen GRUs with paired shifted-exit training."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic

from scripts import run_minigrid_key_balance as balance
from scripts import run_minigrid_matched_transfer as matched
from scripts import run_minigrid_recurrent_transfer as base
from scripts.run_minigrid_cue_reward import CUES
from scripts.run_minigrid_key_balance import Row
from src.adapters.minigrid_exit_vision import ExitVision, UPDATES, exit_features
from src.adapters.minigrid_return_gru import FEATURES, ReturnGRU
from src.core.minigrid_key_door import predefined_exit_probe_layouts, predefined_exit_train_layouts
from src.shared.process_memory import ProcessRssSampler
from src.shared.torch_runtime import require_torch

ARMS = ("masked", "rich")
SEEDS = matched.SEEDS
TRAIN = predefined_exit_train_layouts()
EXTRA = ("one_six", "two_three", "two_five")
PROBES = (
    *matched.PROBES,
    *(
        (EXTRA[i // 4], room, cue)
        for i, room in enumerate(predefined_exit_probe_layouts())
        for cue in CUES
    ),
)
MAX_SECONDS = 300
MAX_REPORT = 5 * 1024**2
Heads = dict[str, dict[int, ExitVision]]


def describe() -> Row:
    return dict(
        study="R4.2-625",
        base="Frozen #621 association after 384 balanced cumulative updates",
        base_train=[r.context for r in balance.TRAIN],
        train="Eight original successes and sixteen new teacher successes, both cue colors.",
        shifted_train=[
            dict(asdict(r), start=r.start_row, exit_column=r.exit_column) for r in TRAIN
        ],
        residual="17-32-7 bias-free ReLU, zero final layer, combined logits, 192 full-batch Adam CE updates at .03",
        masked="12 original features and 5 zeros",
        rich="12 original features plus wall ahead and closed door left/right beside and one row ahead",
        probes=[
            dict(
                group=g,
                context=r.context,
                cue=c,
                approach=r.start_row - r.branch_row,
                branch=r.branch_row,
                swapped=r.swap_keys,
                exit_column=r.exit_column,
            )
            for g, r, c in PROBES
        ],
        seeds=dict(model=SEEDS, train=17, probe_test=23),
        limits=dict(
            resets=1568,
            steps=25088,
            steps_per_episode=16,
            updates=9216,
            seconds=MAX_SECONDS,
            rss_bytes=base.MAX_RSS,
            report_bytes=MAX_REPORT,
        ),
    )


def _demonstrate(study: base.Study, originals: tuple[base.Trace, ...]) -> tuple[base.Trace, ...]:
    replay = [trace for trace in originals if sum(r for _, _, r in trace) > 0]
    if len(replay) != 8:
        raise ValueError("expected eight original successes")
    for room in TRAIN:
        for cue in CUES:
            trace = study.play(room, cue, "teacher", "shifted_train")
            if study.rows[-1]["total_return"] <= 0:
                raise ValueError("shifted demonstration failed")
            replay.append(trace)
    balance._check_work(study, 16, training=True)
    return tuple(replay)


def _adapt(
    train: base.Study,
    policies: dict[int, ReturnGRU],
    heads: Heads,
    arms: dict[str, Row],
    data: tuple[base.Trace, ...],
) -> None:
    for seed, policy in policies.items():
        for name in ARMS:
            train.guard()
            head = ExitVision(policy, seed=seed, rich=name == "rich")
            heads[name][seed] = head
            arms[name]["initial"][seed] = head.digest()
        if arms["masked"]["initial"][seed] != arms["rich"]["initial"][seed]:
            raise ValueError("unmatched initial policies")
        for name in ARMS:
            head = heads[name][seed]
            fit = head.fit(data, train.guard)
            if not (
                head.updates == head.updates_attempted == fit["updates"] == UPDATES
                and fit["transitions"] == sum(map(len, data))
            ):
                raise ValueError("incorrect residual work")
            if policy.digest() != train.stages[-1]["fits"]["association"][seed]["weights"]:
                raise ValueError("adaptation changed base")
            arms[name]["fits"][seed] = dict(fit, weights=head.digest())


def _probe(train: base.Study, seed: int, head: ExitVision, arm: Row) -> None:
    study = base.Study(train.guard)
    study.stages.extend(train.stages)
    record: Row = dict(episodes=study.rows)
    arm["probes"][seed] = record
    try:
        for group, room, cue in PROBES:
            trace = study.play(room, cue, "recurrent", group, head)
            row = study.rows[-1]
            matched._diagnose(trace, row, room)
            # Store the exact visual stream only after the episode closes.
            for i, (obs, _, _) in enumerate(trace):
                row["feature_masks"][i] |= sum(
                    int(bit) << j
                    for j, bit in enumerate(exit_features(obs, rich=head.rich))
                    if j >= FEATURES
                )
    finally:
        record["work"] = asdict(study.work)
    balance._check_work(study, 64, training=False)
    if (
        head.digest() != arm["fits"][seed]["weights"]
        or not head.updates == head.updates_attempted == UPDATES
        or not head.policy.updates == head.policy.updates_attempted == base.UPDATES
    ):
        raise ValueError("probe changed frozen policy")
    arm["scores"][seed] = matched._scores(study.rows, PROBES)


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
            raise RuntimeError("exit vision study exceeded resources or RSS unavailable")

    train, shifted = base.Study(guard), base.Study(guard)
    policies: dict[int, ReturnGRU] = {}
    heads: Heads = {name: {} for name in ARMS}
    arms: dict[str, Row] = {name: dict(initial={}, fits={}, probes={}, scores={}) for name in ARMS}
    report: Row = dict(
        status="incomplete",
        protocol=describe(),
        training=train.rows,
        stages=train.stages,
        shifted=shifted.rows,
        arms=arms,
    )
    try:
        with memory:
            guard()
            if require_torch().get_num_threads() != 1:
                raise RuntimeError("set OMP_NUM_THREADS=MKL_NUM_THREADS=1 before launch")
            if (len(balance.TRAIN), len(TRAIN), len(PROBES), len(SEEDS)) != (4, 8, 64, 12):
                raise ValueError("incorrect study schedule")
            for seed in SEEDS:
                guard()
                policies[seed] = ReturnGRU(seed=seed, association=True)
            originals = balance._train(
                train, {"association": policies}, balanced_arms=("association",)
            )
            data = _demonstrate(shifted, originals)
            _adapt(train, policies, heads, arms, data)
            for name in ARMS:
                for seed, head in heads[name].items():
                    _probe(train, seed, head, arms[name])
            guard()
        guard()
        report["status"] = "complete"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"[:512]
    for name, arm in arms.items():
        arm["updates"] = sum(h.updates for h in heads[name].values())
        arm["updates_attempted"] = sum(h.updates_attempted for h in heads[name].values())
    report.update(
        train_work=asdict(train.work),
        shifted_work=asdict(shifted.work),
        base_updates=sum(m.updates for m in policies.values()),
        base_attempted=sum(m.updates_attempted for m in policies.values()),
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
            raise ValueError("exit vision report exceeds fixed output budget")
        output.write(body)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
