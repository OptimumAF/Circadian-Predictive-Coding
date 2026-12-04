"""Fit a fixed reward-table pair and play native MiniGrid cue/key/door probes."""

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import monotonic
from typing import Any

import numpy as np

from src.core.minigrid_key_door import (
    CueKeyDoorTeacher,
    MiniGridKeyDoorLayout,
    _public_image,
    predefined_layouts,
)
from src.infra.minigrid_key_door import MiniGridKeyDoor
from src.shared.process_memory import ProcessRssSampler


MAX_STEPS = 16
MAX_RESETS = 24
MAX_TOTAL_STEPS = MAX_STEPS * MAX_RESETS
MAX_BACKUPS = 384
MAX_SECONDS = 45
MAX_RSS = 320 * 1024**2
MAX_REPORT = 192 * 1024
DISCOUNT = 0.95
CUES = ("blue", "red")
METHODS = ("memoryless", "remembered_cue")
Observation = tuple[float, ...]
State = tuple[float, ...]
Table = dict[State, dict[int, tuple[float, int]]]


@dataclass(frozen=True)
class Transition:
    observation: Observation
    action: int
    reward: float


@dataclass(frozen=True)
class Trace:
    role: str
    transitions: tuple[Transition, ...]


@dataclass
class Work:
    resets_attempted: int = 0
    resets_returned: int = 0
    closes_confirmed: int = 0
    steps_attempted: int = 0
    steps_returned: int = 0
    training_steps_returned: int = 0
    teacher_calls: int = 0
    policy_calls: int = 0
    backups: int = 0


def describe() -> dict[str, Any]:
    return {
        "protocol": "minigrid_public_cue_monte_carlo_control_v1",
        "layouts": ["A", "B", "C_train"],
        "cues": list(CUES),
        "training_seed": 17,
        "training_episodes": 12,
        "training_behavior": "public teacher, genuine and behavior-only flipped first cue",
        "development_seed": 23,
        "development_episode_role": "probe_test",
        "development_episodes_per_method": 6,
        "methods": list(METHODS),
        "discount": DISCOUNT,
        "estimator": "every-visit mean empirical discounted return per observed action",
        "unknown_action": 6,
        "final_calls": 0,
        "limits": {
            "resets": MAX_RESETS,
            "steps": MAX_TOTAL_STEPS,
            "backups": MAX_BACKUPS,
            "steps_per_episode": MAX_STEPS,
            "seconds": MAX_SECONDS,
            "rss_bytes": MAX_RSS,
        },
    }


def visible_cue(observation: Observation) -> tuple[int, int]:
    image = _public_image(observation)
    indices = np.argwhere(image[:, :, 0] == 6)
    if len(indices) != 1:
        raise ValueError("expected exactly one initially public MiniGrid cue")
    x, y = map(int, indices[0])
    color = int(image[x, y, 1])
    if color not in (0, 2):
        raise ValueError("initial public cue must be red or blue")
    return (x * 7 + y) * 3 + 1, color


def flipped_public_cue(observation: Observation) -> Observation:
    offset, color = visible_cue(observation)
    replacement = 2.0 * (2 - color) / 5.0 - 1.0
    return observation[:offset] + (replacement,) + observation[offset + 1 :]


def state_key(observation: Observation, memory: int | None) -> State:
    return observation if memory is None else (*observation, float(memory))


def fit(traces: list[Trace], *, remember: bool, work: Work, guard: Callable[[], None]) -> Table:
    if any(trace.role != "train" or not trace.transitions for trace in traces):
        raise ValueError("reward-table fitting accepts only nonempty TRAIN traces")
    table: Table = {}
    for trace in traces:
        memory = visible_cue(trace.transitions[0].observation)[1] if remember else None
        discounted = 0.0
        for transition in reversed(trace.transitions):
            guard()
            if work.backups >= MAX_BACKUPS:
                raise ValueError("fixed reward backup limit exhausted")
            discounted = transition.reward + DISCOUNT * discounted
            actions = table.setdefault(state_key(transition.observation, memory), {})
            total, count = actions.get(transition.action, (0.0, 0))
            actions[transition.action] = total + discounted, count + 1
            work.backups += 1
    return table


def greedy(table: Table, observation: Observation, memory: int | None) -> int:
    actions = table.get(state_key(observation, memory), {})
    if not actions:
        return 6
    return min(actions, key=lambda action: (-actions[action][0] / actions[action][1], action))


def run() -> dict[str, Any]:
    started = monotonic()
    memory = ProcessRssSampler(interval_seconds=0.01)
    work = Work()
    report: dict[str, Any] = {
        "status": "incomplete",
        "reason": None,
        "protocol": describe(),
        "episodes": [],
        "methods": {},
    }

    def guard() -> None:
        memory.sample()
        if (
            memory.peak_bytes is None
            or memory.peak_bytes > MAX_RSS
            or monotonic() - started >= MAX_SECONDS
        ):
            raise RuntimeError("MiniGrid comparison resource limit exceeded")

    def play(
        layout: MiniGridKeyDoorLayout,
        cue: str,
        behavior: str,
        table: Table | None = None,
    ) -> Trace:
        guard()
        if work.resets_attempted >= MAX_RESETS:
            raise ValueError("fixed MiniGrid reset limit exhausted")
        training = table is None
        role = "train" if training else "probe_test"
        seed = 17 if training else 23
        episode_id = f"cue-reward-{work.resets_attempted}"
        row: dict[str, Any] = {
            "episode_id": episode_id,
            "role": role,
            "controller": behavior,
            "context": layout.context,
            "cue": cue,
            "status": "incomplete",
            "actions": [],
            "rewards": [],
        }
        report["episodes"].append(row)
        work.resets_attempted += 1
        trace: list[Transition] = []
        episode = MiniGridKeyDoor(layout, cue, seed, MAX_STEPS, role=role, episode_id=episode_id)
        work.resets_returned += 1
        try:
            with episode:
                teacher = CueKeyDoorTeacher() if training else None
                initial = episode.observation
                remembered = visible_cue(initial)[1] if behavior == "remembered_cue" else None
                while not episode.terminal:
                    guard()
                    if work.steps_attempted >= MAX_TOTAL_STEPS or len(trace) >= MAX_STEPS:
                        raise ValueError("fixed MiniGrid step limit exhausted")
                    observed = episode.observation
                    if teacher is not None:
                        supplied = (
                            flipped_public_cue(observed)
                            if not trace and behavior == "flipped_teacher"
                            else observed
                        )
                        work.teacher_calls += 1
                        action = teacher.choose_action(supplied)
                    else:
                        assert table is not None
                        work.policy_calls += 1
                        action = greedy(table, observed, remembered)
                    if action not in episode.legal_actions:
                        raise ValueError("controller produced an illegal native action")
                    row["actions"].append(action)
                    work.steps_attempted += 1
                    stepped = episode.step(action)
                    work.steps_returned += 1
                    if training:
                        work.training_steps_returned += 1
                    reward = float(stepped["reward"])
                    trace.append(Transition(observed, action, reward))
                    row["rewards"].append(reward)
                row["status"] = "complete"
        finally:
            receipt = episode.report
            row.update(
                closed=receipt["closed"],
                terminated=receipt["terminated"],
                truncated=receipt["truncated"],
                total_return=receipt["total_return"],
                native_steps_attempted=receipt["environment_steps_attempted"],
                native_steps_returned=receipt["environment_steps"],
                work_may_be_unobserved=receipt["failure_work_may_be_unobserved"],
            )
            work.closes_confirmed += int(receipt["closed"])
        return Trace(role, tuple(trace))

    try:
        with memory:
            layouts = predefined_layouts()[:3]
            train = [
                play(layout, cue, behavior)
                for layout in layouts
                for cue in CUES
                for behavior in ("teacher", "flipped_teacher")
            ]
            tables = {
                method: fit(train, remember=method == "remembered_cue", work=work, guard=guard)
                for method in METHODS
            }
            expected_backups = 2 * work.training_steps_returned
            for method, table in tables.items():
                result: dict[str, Any] = {
                    "entries": len(table),
                    "state_actions": sum(len(actions) for actions in table.values()),
                    "training_backups": work.training_steps_returned,
                }
                report["methods"][method] = result
                begin = len(report["episodes"])
                for layout in layouts:
                    for cue in CUES:
                        play(layout, cue, method, table)
                observed = report["episodes"][begin:]
                result["successes"] = sum(row["total_return"] > 0 for row in observed)
                result["total_return"] = sum(row["total_return"] for row in observed)
                result["probe_calls"] = sum(row["native_steps_returned"] for row in observed)
            if (
                work.resets_returned != MAX_RESETS
                or work.closes_confirmed != MAX_RESETS
                or work.backups != expected_backups
                or work.steps_attempted != work.steps_returned
                or work.steps_returned != work.policy_calls + work.teacher_calls
            ):
                raise ValueError("MiniGrid comparison work differed from its declared scope")
            guard()
            report["status"] = "complete"
    except Exception as error:
        report.update(status="incomplete", reason=f"{type(error).__name__}: {error}"[:512])
    report["work"] = asdict(work)
    report["process_rss"] = asdict(memory.snapshot()) if memory.peak_bytes is not None else None
    report["elapsed_seconds"] = monotonic() - started
    if report["status"] == "complete" and (
        report["elapsed_seconds"] >= MAX_SECONDS
        or memory.peak_bytes is None
        or memory.peak_bytes > MAX_RSS
    ):
        report.update(
            status="incomplete", reason="MiniGrid comparison terminal resource limit exceeded"
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.describe:
        if args.output is not None:
            parser.error("--describe accepts no output path")
        print(json.dumps(describe(), indent=2))
        return 0
    if args.output is None:
        parser.error("supply a new --output path")
    with args.output.open("x", encoding="utf8", newline="\n") as output:
        report = run()
        body = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if len(body.encode("utf8")) > MAX_REPORT:
            raise ValueError("MiniGrid report exceeds its fixed output limit")
        output.write(body)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
