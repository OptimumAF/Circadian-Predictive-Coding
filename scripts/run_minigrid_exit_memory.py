"""Compare learned door repair with and without the preceding public view."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from typing import Any

from scripts import run_minigrid_exit_vision as vision
from scripts import run_minigrid_key_balance as balance
from scripts import run_minigrid_matched_transfer as matched
from scripts import run_minigrid_recurrent_transfer as base
from scripts.run_minigrid_key_balance import Row
from src.adapters.minigrid_exit_memory import Bits, ExitMemory, REPLAY, UPDATES, training_views
from src.adapters.minigrid_exit_sensor import sense_exit
from src.adapters.minigrid_exit_vision import ExitVision, exit_features
from src.adapters.minigrid_return_gru import Observation, ReturnGRU
from src.shared.process_memory import ProcessRssSampler
from src.shared.torch_runtime import require_torch

ARMS = ("frame", "history")
MODES = (*REPLAY, "no_preview")
SHIFTED = tuple(p for p in vision.PROBES if p[1].exit_column != 3)
MAX_SECONDS = 420
MAX_REPORT = 16 * 1024**2
Heads = dict[str, dict[int, ExitMemory]]


def describe() -> Row:
    parent = vision.describe()
    return dict(
        study="R4.2-628",
        frozen="Reproduce #625 association and rich visual residual on TRAIN",
        train=parent["base_train"],
        shifted_train=parent["shifted_train"],
        repair="7-32 ReLU-2 logits, 192 full-batch Adam BCE updates at .03, threshold logits >= 0",
        views=REPLAY,
        arms=dict(
            frame="five exit bits + two zeros", history="five exit bits + previous row-4 bearings"
        ),
        probes=parent["probes"],
        modes=dict(
            clear="all",
            obscured="shifted, hide door",
            ambiguous="shifted, mirror door",
            no_preview="shifted, hide door and earlier preview",
        ),
        seeds=parent["seeds"],
        limits=dict(
            resets=3872,
            steps=61952,
            steps_per_episode=16,
            updates=11520,
            seconds=MAX_SECONDS,
            rss_bytes=base.MAX_RSS,
            report_bytes=MAX_REPORT,
        ),
    )


def _mask(bits: Bits) -> int:
    return sum(int(bit) << i for i, bit in enumerate(bits))


class SensorPolicy:
    """Only the sensor sees the clean observation. Log the actual network inputs."""

    def __init__(self, model: ExitMemory, mode: str, row: Row) -> None:
        self.model, self.mode = model, mode
        self.inputs: list[int] = []
        self.frames: list[int] = []
        row.update(repair_inputs=self.inputs, feature_masks=self.frames)

    def act(self, observation: Observation, hidden: Any) -> tuple[int, Any]:
        sensed = sense_exit(observation, self.mode)
        action, state, frame, inputs = self.model.step(sensed, hidden)
        self.inputs.append(_mask(inputs))
        self.frames.append(_mask(frame))
        return action, state


def _audit(trace: base.Trace, row: Row, mode: str) -> None:
    # Only after native closure. Pin the whole sensed image at the first side-door
    # decision for left/right comparisons, including any unencoded pixels.
    targets = []
    for i, (obs, _, _) in enumerate(trace):
        frame = exit_features(obs, rich=True)
        targets.append(_mask(frame[-2:]))
        if frame[-5] and targets[-1] and "decision" not in row:
            sensed = sense_exit(obs, mode)
            row.update(decision=i, image_sha256=sha256(json.dumps(sensed).encode()).hexdigest())
    row["targets"] = targets
    if not len(row["repair_inputs"]) == len(row["feature_masks"]) == len(trace):
        raise ValueError("incomplete visual trace")


def _fit_vision(
    train: base.Study,
    shifted: base.Study,
    report: Row,
    policies: dict[int, ReturnGRU],
    rich: dict[int, ExitVision],
    *,
    seeds: tuple[int, ...] = vision.SEEDS,
) -> tuple[base.Trace, ...]:
    """Recreate the same TRAIN trajectories and frozen rich policies for both studies."""
    if (
        len(vision.SEEDS),
        len(vision.PROBES),
        len(SHIFTED),
        len(vision.TRAIN),
        len(balance.TRAIN),
    ) != (12, 64, 32, 8, 4):
        raise ValueError("unexpected schedule")
    if seeds not in (vision.SEEDS, tuple(range(64, 88)), tuple(range(64, 100))):
        raise ValueError("unexpected fit seeds")
    for seed in seeds:
        train.guard()
        policies[seed] = ReturnGRU(seed=seed, association=True)
    originals = balance._train(train, {"association": policies}, balanced_arms=("association",))
    data = vision._demonstrate(shifted, originals)
    for seed, policy in policies.items():
        train.guard()
        visual = rich[seed] = ExitVision(policy, seed=seed, rich=True)
        fit = visual.fit(data, train.guard)
        if (
            visual.updates != vision.UPDATES
            or fit["transitions"] != 290
            or policy.digest() != train.stages[-1]["fits"]["association"][seed]["weights"]
        ):
            raise ValueError("unmatched visual fit")
        report["rich"][seed] = dict(fit, weights=visual.digest())
    return data


def _fit(
    train: base.Study,
    shifted: base.Study,
    report: Row,
    policies: dict[int, ReturnGRU],
    rich: dict[int, ExitVision],
    heads: Heads,
) -> None:
    data = _fit_vision(train, shifted, report, policies, rich)
    views = training_views(data, train.guard)
    if len(views) != 290 * len(REPLAY):
        raise ValueError("unexpected TRAIN replay")
    for seed, visual in rich.items():
        for name in ARMS:
            head = heads[name][seed] = ExitMemory(visual, seed=seed, history=name == "history")
            arm = report["arms"][name]
            initial = head.digest()
            result = head.fit(views, train.guard)
            if (
                not head.updates == head.updates_attempted == UPDATES
                or visual.digest() != report["rich"][seed]["weights"]
            ):
                raise ValueError("repair changed frozen weights or work")
            arm["fits"][seed] = dict(result, initial=initial, weights=head.digest())
        if len({arm["fits"][seed]["initial"] for arm in report["arms"].values()}) != 1:
            raise ValueError("unmatched initial repair weights")


def _probe(train: base.Study, model: ExitMemory, arm: Row, seed: int, mode: str) -> None:
    probes = vision.PROBES if mode == "clear" else SHIFTED
    study = base.Study(train.guard)
    study.stages.extend(train.stages)
    record: Row = dict(episodes=study.rows)
    arm["probes"].setdefault(seed, {})[mode] = record
    try:
        for group, room, cue in probes:
            log: Row = {}
            controller = SensorPolicy(model, mode, log)
            trace = study.play(room, cue, "recurrent", group, controller)
            row = study.rows[-1]
            matched._diagnose(trace, row, room)
            row.update(log)
            _audit(trace, row, mode)
    finally:
        record["work"] = asdict(study.work)
    balance._check_work(study, len(probes), training=False)
    if model.digest() != arm["fits"][seed]["weights"] or any(
        obj.updates != expected or obj.updates_attempted != expected
        for obj, expected in (
            (model, UPDATES),
            (model.vision, vision.UPDATES),
            (model.vision.policy, base.UPDATES),
        )
    ):
        raise ValueError("probe changed frozen policy")
    arm["scores"].setdefault(seed, {})[mode] = matched._scores(study.rows, probes)


def _work(models: dict) -> Row:
    return dict(
        updates=sum(m.updates for m in models.values()),
        attempted=sum(m.updates_attempted for m in models.values()),
    )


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
            raise RuntimeError("exit memory study exceeded resources or RSS unavailable")

    train, shifted = base.Study(guard), base.Study(guard)
    policies: dict[int, ReturnGRU] = {}
    rich: dict[int, ExitVision] = {}
    heads: Heads = {name: {} for name in ARMS}
    arms: dict[str, Row] = {name: dict(fits={}, probes={}, scores={}) for name in ARMS}
    report: Row = dict(
        status="incomplete",
        protocol=describe(),
        training=train.rows,
        stages=train.stages,
        shifted=shifted.rows,
        rich={},
        arms=arms,
    )
    try:
        with memory:
            guard()
            if require_torch().get_num_threads() != 1:
                raise RuntimeError("set OMP_NUM_THREADS=MKL_NUM_THREADS=1 before launch")
            _fit(train, shifted, report, policies, rich, heads)
            for name in ARMS:
                for seed, model in heads[name].items():
                    for mode in MODES:
                        _probe(train, model, arms[name], seed, mode)
            guard()
        guard()
        report["status"] = "complete"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"[:512]
    for name in ARMS:
        arms[name]["work"] = _work(heads[name])
    report.update(
        train_work=asdict(train.work),
        shifted_work=asdict(shifted.work),
        base_work=_work(policies),
        rich_work=_work(rich),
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
            raise ValueError("exit memory report exceeds fixed output budget")
        output.write(body)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
