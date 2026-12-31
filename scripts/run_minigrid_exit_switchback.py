"""Separate heading transfer, a new corner, and short north-only route training."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
from time import monotonic
from typing import Any

from scripts import run_minigrid_exit_bend as bend
from scripts import run_minigrid_exit_memory as prior
from scripts import run_minigrid_key_balance as balance
from scripts import run_minigrid_matched_transfer as matched
from scripts import run_minigrid_recurrent_transfer as base
from scripts.run_minigrid_cue_reward import CUES
from scripts.run_minigrid_key_balance import Row
from src.adapters.minigrid_exit_bend import BendRecall, MODES, UPDATES, bend_view
from src.adapters.minigrid_exit_gate import GatedRecall, GateView
from src.adapters.minigrid_exit_recall import ExitRecall
from src.adapters.minigrid_exit_shutter import _heading
from src.adapters.minigrid_exit_switchback import RouteRecall, switch_view
from src.adapters.minigrid_exit_vision import ExitVision
from src.adapters.minigrid_gate_pixels import gate_pixels
from src.adapters.minigrid_late_exit import LateRecall
from src.adapters.minigrid_return_gru import Observation, ReturnGRU
from src.core.minigrid_key_door import (
    CueKeyDoorTeacher,
    MiniGridKeyDoorLayout,
    _public_image,
    predefined_rotated_bend_layouts,
    predefined_switchback_probe_layouts,
    predefined_switchback_train_layouts,
)
from src.shared.process_memory import ProcessRssSampler
from src.shared.torch_runtime import require_torch

SEEDS = tuple(range(64, 76))
TRAIN = predefined_switchback_train_layouts()
ROTATIONS = (0, 1, 2, 3)
MAX_SECONDS = 900
MAX_REPORT = 32 * 1024**2
# Compare unmodified and joint policies under the same camera in each family.
ARMS = (
    ("single_reference", False, False, "intact"),
    ("double_reference", True, False, "intact"),
    ("single_joint", False, True, "intact"),
    *((f"double_{mode}", True, True, mode) for mode in MODES),
)


def schedule(double: bool, rotation: int) -> tuple[tuple[str, MiniGridKeyDoorLayout, str], ...]:
    layouts = predefined_switchback_probe_layouts if double else predefined_rotated_bend_layouts
    return tuple((r.geometry, r, c) for r in layouts(rotation) for c in CUES)


def describe() -> Row:
    return dict(
        study="R4.2-644",
        seeds=dict(model=SEEDS, train=17, probe_test=23),
        reference="Reconstruct #641. No double-corner data in reference.",
        joint="32 short north TRAIN routes, eight input channels, shared 16-unit memory, 192 updates",
        train=[r.context for r in bend.TRAIN + TRAIN],
        cues=CUES,
        arms=ARMS,
        rooms=[
            [
                dict(asdict(r), start=r.start_row, door=(r.exit_column, r.exit_row))
                for _, r, c in schedule(double, k)
                if c == CUES[0]
            ]
            for double in (False, True)
            for k in ROTATIONS
        ],
        limits=dict(
            resets=10824,
            steps=173184,
            steps_per_episode=16,
            updates=13824,
            seconds=MAX_SECONDS,
            rss_bytes=base.MAX_RSS,
            report_bytes=MAX_REPORT,
        ),
    )


class SwitchTeacher(CueKeyDoorTeacher):
    """TRAIN only. Remember the first forced turn and follow the corridor back to north."""

    def __init__(self) -> None:
        super().__init__()
        self.turns: list[int] = []

    def choose_action(self, observation: Observation) -> int:
        image = _public_image(observation)
        if self._phase == "approach_door" and image[3, 5, 0] == 2:
            if len(self.turns) == 1:
                turn = 1 - self.turns[0]
            else:
                expected = 1 if not self.turns else 4
                choices = [i for i, x in enumerate((2, 4)) if image[x, 6, 0] == expected]
                if len(choices) != 1:
                    raise ValueError("expected one opening or one visible side door")
                turn = choices[0]
            self.turns.append(turn)
            return turn
        return super().choose_action(observation)


class Camera:
    def __init__(self, model: BendRecall, double: bool, mode: str) -> None:
        self.model = model
        self.sensor = (
            model.training_sensor()
            if isinstance(model, LateRecall)
            else (switch_view if double else bend_view)
        )
        if mode == "early":
            if not isinstance(model, GatedRecall) or model.fixed:
                raise ValueError("early write requires the learned gate")
            self.sensor = GateView(model.gate, fixed=False, early=True)
        self.mode = mode

    def act(self, observation: Observation, hidden: Any) -> tuple[int, Any]:
        action, state, _, _ = self.model.step(self.sensor(observation), hidden, mode=self.mode)
        return action, state


def _audit(trace: base.Trace, row: Row, room: MiniGridKeyDoorLayout, camera: Camera) -> None:
    """Post-close only. Include failures before the decision in all route denominators."""
    matched._diagnose(trace, row, room)
    initial = _heading(trace[0][0][-1])
    if initial != (3 + room.rotation) % 4:
        raise ValueError("incorrect initial heading")
    double = room.geometry.startswith("switch_")
    first = int(room.switch_side > 0) if double else int(room.exit_column > room.center_column)
    key = row["target"]
    prefix = (
        [2] * (room.start_row - room.branch_row)
        + [key, 3, 1 - key]
        + [2] * (room.branch_row - room.corner_row)
    )
    corner = len(prefix)
    prefix.extend([first] + [2] * room.lateral_steps)
    second = len(prefix)
    if double:
        north = room.corner_row - room.exit_row
        prefix.extend([1 - first] + [2] * (north + max(0, room.return_cost - 1)))
        outer = abs(room.exit_column - room.center_column) > room.lateral_steps
        target = first if outer else 1 - first
    else:
        target = first if room.exit_row == 4 else 1 - first
    decision = len(prefix)
    actions = row["actions"]
    reached = len(actions) > decision and actions[:decision] == prefix
    chosen = actions[decision] if reached else None
    row.update(
        initial=initial,
        turned=actions[: corner + 1] == prefix[: corner + 1],
        second=double and actions[: second + 1] == prefix[: second + 1],
        reached=reached,
        choice=chosen,
        target_choice=target,
        correct=chosen == target,
    )
    # Store only hashes, with absolute direction removed for cross-rotation comparison.
    central, history = sha256(), sha256()
    signals = []
    headings = []
    # Reconstruct the shutter from a fresh episode state after closing the simulator.
    sensor = Camera(camera.model, double, camera.mode).sensor
    for i, (obs, _, _) in enumerate(trace[: decision + 1]):
        frame, bits, _ = camera.model.split(sensor(obs), initial)
        heading = (_heading(frame[-1]) - initial) % 4
        headings.append(heading)
        raw = pack("<147dB", *frame[:-1], heading)
        central.update(raw)
        history.update(raw)
        history.update(bytes(round(2 * b) for b in camera.model.intervention(bits, camera.mode)))
        if any(bits):
            signals.append((i, prior._mask(bits)))
            if isinstance(camera.model, GatedRecall):
                # Audit the actual raw evidence, including writes on blank frames.
                row["write_columns"] = prior._mask(gate_pixels(obs)[0][:7])
    row.update(
        headings=headings,
        signals=signals,
        center_sha256=central.hexdigest(),
        history_sha256=history.hexdigest(),
        lag=decision - signals[0][0] if reached and len(signals) == 1 else None,
    )


def _scores(rows: list[Row], double: bool, rotation: int) -> Row:
    scores = matched._scores(rows, schedule(double, rotation))
    for group, result in scores.items():
        batch = [r for r in rows if r["group"] == group]
        pairs = [(batch[i], batch[i + 4]) for i in range(len(batch)) if i % 8 < 4]
        seen = [(a, b) for a, b in pairs if a["reached"] and b["reached"]]
        result.update(
            turned=sum(r["turned"] for r in batch),
            second=sum(r["second"] for r in batch),
            reached=sum(r["reached"] for r in batch),
            correct=sum(r["correct"] for r in batch),
            paired=len(seen),
            same_center=sum(a["center_sha256"] == b["center_sha256"] for a, b in seen),
            same_history=sum(a["history_sha256"] == b["history_sha256"] for a, b in seen),
            both_choices=sum(a["correct"] and b["correct"] for a, b in seen),
        )
    return scores


def _probe(
    train: base.Study, report: Row, seed: int, reference: BendRecall, joint: RouteRecall
) -> None:
    for name, double, extended, mode in ARMS:
        model: BendRecall = joint if extended else reference
        for k in ROTATIONS:
            study = base.Study(train.guard)
            study.stages.extend(train.stages)
            record: Row = dict(episodes=study.rows)
            report["probes"].setdefault(seed, {}).setdefault(name, {})[k] = record
            try:
                for group, room, cue in schedule(double, k):
                    camera = Camera(model, double, mode)
                    trace = study.play(room, cue, "recurrent", group, camera)
                    _audit(trace, study.rows[-1], room, camera)
            finally:
                record["work"] = asdict(study.work)
            balance._check_work(study, 32, training=False)
            report["scores"].setdefault(seed, {}).setdefault(name, {})[k] = _scores(
                study.rows, double, k
            )
            expected = report["joint" if extended else "straight"]["fits"][seed]["weights"]
            if (
                model.digest() != expected
                or model.bend_updates != UPDATES
                or model.bend_attempted != UPDATES
            ):
                raise ValueError("probe changed weights or work")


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
            raise RuntimeError("route resources exceeded or RSS unavailable")

    train, shifted, cap = base.Study(guard), base.Study(guard), base.Study(guard)
    single = base.Study(guard, teacher_factory=bend.BendTeacher)
    double = base.Study(guard, teacher_factory=SwitchTeacher)
    policies: dict[int, ReturnGRU] = {}
    rich: dict[int, ExitVision] = {}
    refs: dict[int, BendRecall] = {}
    models: dict[int, RouteRecall] = {}
    report: Row = dict(
        status="incomplete",
        protocol=describe(),
        training=train.rows,
        stages=train.stages,
        shifted=shifted.rows,
        cap=cap.rows,
        single=single.rows,
        double=double.rows,
        rich={},
        straight=dict(fits={}),
        joint=dict(fits={}),
        probes={},
        scores={},
    )
    try:
        with memory:
            guard()
            if require_torch().get_num_threads() != 1:
                raise RuntimeError("expected one CPU thread")
            if (len(SEEDS), len(ARMS), len(TRAIN), len(ROTATIONS)) != (12, 7, 8, 4) or any(
                len(schedule(d, k)) != 32 for d in (False, True) for k in ROTATIONS
            ):
                raise ValueError("unexpected route schedule")
            demos = bend._fit_reference(
                train, shifted, cap, single, report, policies, rich, refs, SEEDS
            )
            routes = tuple(
                double.play(r, c, "teacher", "switch_train") for r in TRAIN for c in CUES
            )
            balance._check_work(double, 16, training=True)
            if any(len(t) != 15 or sum(r for _, _, r in t) <= 0 for t in routes):
                raise ValueError("unsuccessful two-corner demonstration")
            replay = demos + tuple(
                tuple((switch_view(o), a, r) for o, a, r in trace) for trace in routes
            )
            for seed, ref in refs.items():
                guard()
                model = models[seed] = RouteRecall(ref, seed=seed)
                fit = model.fit_bends(replay, guard)
                if (
                    fit["examples"] != 480
                    or ExitRecall.digest(model) != ExitRecall.digest(ref)
                    or ref.digest() != report["straight"]["fits"][seed]["weights"]
                ):
                    raise ValueError("changed frozen backbone or schedule")
                report["joint"]["fits"][seed] = dict(fit, weights=model.digest())
            for seed, ref in refs.items():
                _probe(train, report, seed, ref, models[seed])
            guard()
        guard()
        report["status"] = "complete"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"[:512]
    report.update(
        training_work=[asdict(t.work) for t in (train, shifted, cap, single, double)],
        base_work=prior._work(policies),
        rich_work=prior._work(rich),
        repair_work=prior._work(refs),
        route_work=[
            dict(
                updates=sum(m.bend_updates for m in cohort.values()),
                attempted=sum(m.bend_attempted for m in cohort.values()),
            )
            for cohort in (refs, models)
        ],
        process_rss=asdict(memory.snapshot()) if memory.peak_bytes is not None else None,
        elapsed_seconds=monotonic() - started,
    )
    if report["elapsed_seconds"] >= MAX_SECONDS:
        report.update(status="incomplete", reason="terminal time budget exceeded")
    if report["status"] != "complete":
        report.pop("scores")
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
            raise ValueError("route report exceeds fixed output budget")
        output.write(body)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
