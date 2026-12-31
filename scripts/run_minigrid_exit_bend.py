"""Measure transfer through a forced right-angle turn to a hidden exit choice."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
from time import monotonic
from typing import Any

from scripts import run_minigrid_exit_geometry as geometry
from scripts import run_minigrid_exit_memory as prior
from scripts import run_minigrid_key_balance as balance
from scripts import run_minigrid_matched_transfer as matched
from scripts import run_minigrid_recurrent_transfer as base
from scripts.run_minigrid_cue_reward import CUES
from scripts.run_minigrid_key_balance import Row
from src.adapters.minigrid_exit_bend import (
    BendRecall,
    MODES,
    UPDATES,
    bend_view,
    intervene,
    split_view,
)
from src.adapters.minigrid_exit_recall import ExitRecall, sequences
from src.adapters.minigrid_exit_shutter import _heading
from src.adapters.minigrid_exit_vision import ExitVision
from src.adapters.minigrid_return_gru import Observation, ReturnGRU
from src.core.minigrid_key_door import (
    CueKeyDoorTeacher,
    MiniGridKeyDoorLayout,
    _public_image,
    predefined_bend_probe_layouts,
    predefined_bend_train_layouts,
)
from src.shared.process_memory import ProcessRssSampler
from src.shared.torch_runtime import require_torch

SEEDS = tuple(range(64, 88))
TRAIN = predefined_bend_train_layouts()
PROBES = tuple((r.geometry, r, cue) for r in predefined_bend_probe_layouts() for cue in CUES)
MAX_SECONDS = 900
MAX_REPORT = 32 * 1024**2


def describe() -> Row:
    return dict(
        study="R4.2-641",
        reference="anchored #638 with identical TRAIN replay, all six geometry views",
        seeds=dict(model=SEEDS, train=17, probe_test=23),
        train=[r.context for r in TRAIN],
        cues=CUES,
        probes=[
            dict(asdict(r), start=r.start_row, door=(r.exit_column, r.exit_row), cue=c)
            for _, r, c in PROBES
        ],
        modes=MODES,
        straight=geometry.VIEWS,
        learner="4 to 16 tanh additive memory, 64 local contexts, seven additive logits",
        fit="192 full-batch Adam steps at .08, squared unit margin on 240 TRAIN actions",
        limits=dict(
            resets=6584,
            steps=105344,
            steps_per_episode=16,
            updates=23040,
            seconds=MAX_SECONDS,
            rss_bytes=base.MAX_RSS,
            report_bytes=MAX_REPORT,
        ),
    )


class BendTeacher(CueKeyDoorTeacher):
    """TRAIN only. At the first dead end take the sole opening, then use the clean view."""

    def __init__(self) -> None:
        super().__init__()
        self.turned = False

    def choose_action(self, observation: Observation) -> int:
        image = _public_image(observation)
        if not self.turned and self._phase == "approach_door" and image[3, 5, 0] == 2:
            openings = [i for i, x in enumerate((2, 4)) if image[x, 6, 0] == 1]
            if len(openings) != 1:
                raise ValueError("expected a single opening at the elbow")
            self.turned = True
            return openings[0]
        return super().choose_action(observation)


class Camera:
    def __init__(self, model: BendRecall, mode: str) -> None:
        self.model = model
        self.mode = mode

    def act(self, observation: Observation, hidden: Any) -> tuple[int, Any]:
        action, state, _, _ = self.model.step(bend_view(observation), hidden, mode=self.mode)
        return action, state


def _audit(trace: base.Trace, row: Row, room: MiniGridKeyDoorLayout, mode: str) -> None:
    """After closure, score the shortest path and check for alternate visual cues."""
    matched._diagnose(trace, row, room)
    key = row["target"]
    elbow = int(room.exit_column == 7)
    choice = elbow if room.exit_row == 4 else 1 - elbow
    prefix = (
        [2] * (room.start_row - room.branch_row) + [key, 3, 1 - key] + [2] * (room.branch_row - 3)
    )
    corner = len(prefix)
    route = prefix + [elbow, 2, 2]
    decision = len(route)
    actions = row["actions"]
    reached = actions[:decision] == route and len(actions) > decision
    actual = actions[decision] if reached else None
    row.update(
        elbow=elbow,
        target_choice=choice,
        turned=actions[: corner + 1] == route[: corner + 1],
        reached=reached,
        choice=actual,
        correct=actual == choice,
    )
    if not reached:
        return
    initial = _heading(trace[0][0][-1])
    center_hash, history = sha256(), sha256()
    glimpses = []
    for i, (obs, _, _) in enumerate(trace[: decision + 1]):
        center, preview, _ = split_view(bend_view(obs), initial)
        center_hash.update(pack("<148d", *center))
        history.update(pack("<152d", *center, *intervene(preview, mode)))
        if any(preview):
            glimpses.append((i, prior._mask(preview)))
    row.update(
        decision=decision,
        glimpses=glimpses,
        lag=decision - glimpses[0][0] if len(glimpses) == 1 else None,
        rotation=(_heading(trace[decision][0][-1]) - initial) % 4,
        center_sha256=center_hash.hexdigest(),
        history_sha256=history.hexdigest(),
    )


def _scores(rows: list[Row]) -> Row:
    scores = matched._scores(rows, PROBES)
    for group, result in scores.items():
        batch = [r for r in rows if r["group"] == group]
        # The schedule varies cue and swap inside each pair of opposing door rows.
        pairs = [(batch[i], batch[i + 4]) for i in range(len(batch)) if i % 8 < 4]
        seen = [(a, b) for a, b in pairs if a["reached"] and b["reached"]]
        result.update(
            turned=sum(r["turned"] for r in batch),
            reached=sum(r["reached"] for r in batch),
            correct=sum(r["correct"] for r in batch),
            paired=len(seen),
            same_center=sum(a["center_sha256"] == b["center_sha256"] for a, b in seen),
            same_history=sum(a["history_sha256"] == b["history_sha256"] for a, b in seen),
            both_choices=sum(a["correct"] and b["correct"] for a, b in seen),
        )
    return scores


def _probe(train: base.Study, report: Row, seed: int, model: BendRecall) -> None:
    for mode in MODES:
        study = base.Study(train.guard)
        study.stages.extend(train.stages)
        record: Row = dict(episodes=study.rows)
        report["bends"].setdefault(seed, {})[mode] = record
        try:
            for group, room, cue in PROBES:
                trace = study.play(room, cue, "recurrent", group, Camera(model, mode))
                _audit(trace, study.rows[-1], room, mode)
        finally:
            record["work"] = asdict(study.work)
        balance._check_work(study, 32, training=False)
        report["scores"].setdefault(seed, {})[mode] = _scores(study.rows)
    for view, distance in geometry.VIEWS:
        geometry._probe(train, report["straight"], seed, model, view, distance, familiar=False)
    if model.bend_attempted != UPDATES or model.bend_updates != UPDATES:
        raise ValueError("bend update budget changed")


def _fit_reference(
    train: base.Study,
    shifted: base.Study,
    cap: base.Study,
    bends: base.Study,
    report: Row,
    policies: dict[int, ReturnGRU],
    rich: dict[int, ExitVision],
    models: dict[int, BendRecall],
    seeds: tuple[int, ...],
) -> tuple[base.Trace, ...]:
    """Replay the original TRAIN schedule without consulting any probe outcomes."""
    guard = train.guard
    data = prior._fit_vision(train, shifted, report, policies, rich, seeds=seeds)
    expanded = sequences(data, guard) + sequences(geometry._demonstrate(cap), guard)
    demos = tuple(bends.play(r, c, "teacher", "bend_train") for r in TRAIN for c in CUES)
    balance._check_work(bends, 16, training=True)
    if any(len(t) != 15 or sum(r for _, _, r in t) <= 0 for t in demos):
        raise ValueError("unsuccessful bend demonstration")
    for seed, visual in rich.items():
        guard()
        model = models[seed] = BendRecall(visual, seed=seed)
        fit = model.fit(expanded, guard, augmented=True)
        frozen = ExitRecall.digest(model)
        learned = model.fit_bends(demos, guard)
        if (
            fit["examples"] != 2814
            or learned["examples"] != 240
            or model.bend_updates != UPDATES
            or model.bend_attempted != UPDATES
            or ExitRecall.digest(model) != frozen
            or visual.digest() != report["rich"][seed]["weights"]
        ):
            raise ValueError("unexpected fit work or frozen parameter change")
        report["straight"]["fits"][seed] = dict(
            repair=fit, frozen=frozen, bend=learned, weights=model.digest()
        )
    return demos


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
            raise RuntimeError("bend resources exceeded or RSS unavailable")

    train, shifted, cap = base.Study(guard), base.Study(guard), base.Study(guard)
    bends = base.Study(guard, teacher_factory=BendTeacher)
    policies: dict[int, ReturnGRU] = {}
    rich: dict[int, ExitVision] = {}
    models: dict[int, BendRecall] = {}
    report: Row = dict(
        status="incomplete",
        protocol=describe(),
        training=train.rows,
        stages=train.stages,
        shifted=shifted.rows,
        cap=cap.rows,
        demonstrations=bends.rows,
        rich={},
        straight=dict(fits={}, transfer={}, scores={}),
        bends={},
        scores={},
    )
    try:
        with memory:
            guard()
            if require_torch().get_num_threads() != 1:
                raise RuntimeError("set OMP_NUM_THREADS=MKL_NUM_THREADS=1 before launch")
            if (
                len(SEEDS),
                len(TRAIN),
                len(PROBES),
                len(MODES),
                len(geometry.PROBES),
                len(geometry.VIEWS),
            ) != (24, 8, 32, 4, 24, 6):
                raise ValueError("unexpected bend schedule")
            _fit_reference(train, shifted, cap, bends, report, policies, rich, models, SEEDS)
            for seed, model in models.items():
                _probe(train, report, seed, model)
            guard()
        guard()
        report["status"] = "complete"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"[:512]
    report.update(
        train_work=asdict(train.work),
        shifted_work=asdict(shifted.work),
        cap_work=asdict(cap.work),
        demo_work=asdict(bends.work),
        base_work=prior._work(policies),
        rich_work=prior._work(rich),
        repair_work=prior._work(models),
        bend_work=dict(
            updates=sum(m.bend_updates for m in models.values()),
            attempted=sum(m.bend_attempted for m in models.values()),
        ),
        process_rss=asdict(memory.snapshot()) if memory.peak_bytes is not None else None,
        elapsed_seconds=monotonic() - started,
    )
    if report["elapsed_seconds"] >= MAX_SECONDS:
        report.update(status="incomplete", reason="terminal time budget exceeded")
    if report["status"] != "complete":
        report.pop("scores")
        report["straight"].pop("scores")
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
            raise ValueError("bend report exceeds fixed output budget")
        output.write(body)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
