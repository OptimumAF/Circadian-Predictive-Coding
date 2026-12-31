"""Measure frozen recurrent recall and development transfer on live MiniGrid episodes."""

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import monotonic
from typing import Any, Protocol

from scripts.run_minigrid_cue_reward import CUES, MAX_STEPS, STAGE_ORDER, flipped_public_cue
from src.adapters.minigrid_return_gru import ReturnGRU
from src.core.minigrid_key_door import (
    CueKeyDoorTeacher,
    MiniGridKeyDoorLayout,
    predefined_distinct_probe_layouts,
    predefined_layouts,
    predefined_probe_layouts,
)
from src.infra.minigrid_key_door import MiniGridKeyDoor
from src.shared.process_memory import ProcessRssSampler
from src.shared.torch_runtime import require_torch

ARMS = ("recurrent", "reset_each_step")
RESETS = 72
UPDATES = 384
MAX_SECONDS = 120
MAX_RSS = 1024**3
MAX_REPORT = 256 * 1024
Trace = tuple[tuple[tuple[float, ...], int, float], ...]
Row = dict[str, Any]


class RecurrentPolicy(Protocol):
    """Only a public frame and episode-local state cross the probe boundary."""

    def act(self, observation: tuple[float, ...], hidden: Any) -> tuple[int, Any]: ...


def describe() -> Row:
    return {
        "study": "R4.2-605",
        "policy": "public local features, GRU(32), seven logits, greedy argmax",
        "fit": "cumulative TRAIN, exp(4 * return-to-go), gamma=.95, Adam lr=.01, 96 steps/stage",
        "stages": [predefined_layouts()[i].context for i in STAGE_ORDER],
        "train": "blue then red, genuine then behavior-only flipped teacher",
        "probe_test": "A/B/C_train both cues after each fit, E/F both cues only after last fit",
        "arms": ARMS,
        "seeds": {"model": 61, "train": 17, "probe_test": 23},
        "limits": {
            "resets": RESETS,
            "steps_per_episode": MAX_STEPS,
            "steps": RESETS * MAX_STEPS,
            "updates": UPDATES,
            "seconds": MAX_SECONDS,
            "rss_bytes": MAX_RSS,
            "report_bytes": MAX_REPORT,
        },
    }


@dataclass
class Work:
    resets_attempted: int = 0
    resets_returned: int = 0
    closes_confirmed: int = 0
    steps_attempted: int = 0
    steps_returned: int = 0
    teacher_calls: int = 0
    policy_calls: int = 0


def _rollout(
    episode: MiniGridKeyDoor,
    row: Row,
    model: RecurrentPolicy | None,
    work: Work,
    guard: Callable[[], None],
    teacher_factory: Callable[[], CueKeyDoorTeacher],
    step_limit: int = MAX_STEPS,
) -> Trace:
    teacher = teacher_factory() if model is None else None
    hidden = None
    trace: list[tuple[tuple[float, ...], int, float]] = []
    while not episode.terminal:
        guard()
        if len(trace) >= step_limit or work.steps_attempted >= RESETS * MAX_STEPS:
            raise ValueError("native step limit exhausted")
        frame = episode.observation
        if model is None:
            assert teacher is not None
            flip = row["controller"] == "flipped_teacher" and not trace
            work.teacher_calls += 1
            action = teacher.choose_action(flipped_public_cue(frame) if flip else frame)
        else:
            work.policy_calls += 1
            action, hidden = model.act(frame, hidden if row["controller"] == "recurrent" else None)
        if type(action) is not int or action not in episode.legal_actions:
            raise ValueError("illegal action")
        row["actions"].append(action)
        work.steps_attempted += 1
        result = episode.step(action)
        work.steps_returned += 1
        reward = float(result["reward"])
        row["rewards"].append(reward)
        # Only the behavior teacher gets a counterfactual cue. Keep the real frame and reward.
        trace.append((frame, action, reward))
    return tuple(trace)


class Study:
    def __init__(
        self,
        guard: Callable[[], None],
        *,
        teacher_factory: Callable[[], CueKeyDoorTeacher] | None = None,
    ) -> None:
        self.teacher_factory = teacher_factory or CueKeyDoorTeacher
        self.guard = guard
        self.work = Work()
        self.rows: list[Row] = []
        self.stages: list[Row] = []

    def play(
        self,
        layout: MiniGridKeyDoorLayout,
        cue: str,
        controller: str,
        group: str,
        model: RecurrentPolicy | None = None,
        *,
        glimpse: str = "original",
    ) -> Trace:
        self.guard()
        if self.work.resets_attempted >= RESETS:
            raise ValueError("native reset limit exhausted")
        role, seed = ("train", 17) if model is None else ("probe_test", 23)
        uid = f"gru-transfer-{len(self.rows)}"
        row: Row = dict(
            episode_id=uid,
            stage=len(self.stages),
            role=role,
            group=group,
            context=layout.context,
            cue=cue,
            controller=controller,
            actions=[],
            rewards=[],
            status="incomplete",
        )
        self.rows.append(row)
        self.work.resets_attempted += 1
        camera: dict[str, Any] = {}
        if glimpse != "original":
            camera["glimpse"] = glimpse
        episode = MiniGridKeyDoor(
            layout, cue, seed, layout.action_limit, role=role, episode_id=uid, **camera
        )
        self.work.resets_returned += 1
        try:
            with episode:
                trace = _rollout(
                    episode,
                    row,
                    model,
                    self.work,
                    self.guard,
                    self.teacher_factory,
                    layout.action_limit,
                )
        finally:
            receipt = episode.report
            if "visible_doors" in receipt:
                row.update(glimpse=receipt["glimpse"], visible_doors=receipt["visible_doors"])
            for name in (
                "closed",
                "terminated",
                "truncated",
                "total_return",
                "environment_steps",
                "environment_steps_attempted",
                "failure_work_may_be_unobserved",
            ):
                row[name] = receipt[name]
            self.work.closes_confirmed += int(row["closed"])
        if (
            not row["closed"]
            or not (row["terminated"] or row["truncated"])
            or row["failure_work_may_be_unobserved"]
            or not trace
            or row["environment_steps"] != len(trace)
            or row["environment_steps_attempted"] != len(trace)
            or row["total_return"] != sum(row["rewards"])
        ):
            raise ValueError("inconsistent native receipt")
        row["status"] = "complete"
        return trace

    def evaluate(self, model: ReturnGRU, current: str, seen: set[str]) -> None:
        for arm in ARMS:
            for room in predefined_layouts()[:3]:
                group = (
                    "current"
                    if room.context == current
                    else "old"
                    if room.context in seen
                    else "unseen"
                )
                for cue in CUES:
                    self.play(room, cue, arm, group, model)
            if len(self.stages) == len(STAGE_ORDER):
                for group, rooms in (
                    ("E", predefined_probe_layouts()),
                    ("F", predefined_distinct_probe_layouts()),
                ):
                    for room, cue in zip(rooms, CUES, strict=True):
                        self.play(room, cue, arm, group, model)

    def execute(self, model: ReturnGRU) -> None:
        train: list[Trace] = []
        seen: set[str] = set()
        for index in STAGE_ORDER:
            room = predefined_layouts()[index]
            stage: Row = {"room": room.context}
            self.stages.append(stage)
            for cue in CUES:
                for teacher in ("teacher", "flipped_teacher"):
                    train.append(self.play(room, cue, teacher, "train"))
            self.guard()
            stage["fit"] = model.fit(tuple(train), self.guard)
            stage["weights"] = model.digest()
            if (
                model.updates != 96 * len(self.stages)
                or model.updates_attempted != model.updates
                or stage["fit"]["transitions"] != sum(map(len, train))
            ):
                raise ValueError("training work differs from fixed schedule")
            self.evaluate(model, room.context, seen)
            if model.digest() != stage["weights"]:
                raise ValueError("probe changed policy weights")
            seen.add(room.context)
        w = self.work
        if not (
            w.resets_attempted == w.resets_returned == w.closes_confirmed == RESETS
            and w.steps_attempted == w.steps_returned == w.teacher_calls + w.policy_calls
            and model.updates == model.updates_attempted == UPDATES
        ):
            raise ValueError("incomplete work accounting")


def scores(rows: list[Row]) -> Row:
    results: Row = {}
    for arm in ARMS:
        results[arm] = {}
        for group in ("current", "old", "unseen", "E", "F"):
            values = [
                row["total_return"]
                for row in rows
                if row["controller"] == arm and row["group"] == group
            ]
            results[arm][group] = {
                "episodes": len(values),
                "successes": sum(v > 0 for v in values),
                "return": sum(values),
            }
    return results


def _new_model() -> ReturnGRU:
    if require_torch().get_num_threads() != 1:
        raise RuntimeError("set OMP_NUM_THREADS=MKL_NUM_THREADS=1 before launch")
    return ReturnGRU()


def run() -> Row:
    started = monotonic()
    memory = ProcessRssSampler(interval_seconds=0.01)

    def guard() -> None:
        if (
            memory.sample() is None
            or memory.peak_bytes is None
            or memory.peak_bytes > MAX_RSS
            or monotonic() - started >= MAX_SECONDS
        ):
            raise RuntimeError("study resource limit exceeded or RSS unavailable")

    study = Study(guard)
    model = None
    report: Row = dict(
        protocol=describe(), status="incomplete", episodes=study.rows, stages=study.stages
    )
    try:
        with memory:
            guard()
            model = _new_model()
            report.update(parameters=model.parameter_count, initial_weights=model.digest())
            study.execute(model)
            guard()
        guard()
        report.update(status="complete", scores=scores(study.rows))
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"[:512]
    report.update(
        work=asdict(study.work),
        updates=model.updates if model else 0,
        updates_attempted=model.updates_attempted if model else 0,
        process_rss=asdict(memory.snapshot()) if memory.peak_bytes is not None else None,
        elapsed_seconds=monotonic() - started,
    )
    if report["status"] == "complete" and report["elapsed_seconds"] >= MAX_SECONDS:
        report.pop("scores")
        report.update(status="incomplete", reason="terminal time limit exceeded")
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
            raise ValueError("study report exceeds output limit")
        output.write(body)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
