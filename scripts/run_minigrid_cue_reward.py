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
RECURRING_METHODS = ("current_only", "cumulative")
STAGE_ORDER = (0, 1, 2, 0)
RECURRING_RESETS = 64
BACKUPS_PER_ARM = 16 * MAX_STEPS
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


def describe(*, recurring: bool = False) -> dict[str, Any]:
    protocol: dict[str, Any] = {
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
    if recurring:
        protocol.update(
            protocol="minigrid_recurring_cue_monte_carlo_control_v1",
            stages=[protocol["layouts"][index] for index in STAGE_ORDER],
            methods=list(RECURRING_METHODS),
            training_episodes=16,
            development_episodes_per_method=24,
            memory="both remember only the initially visible cue within each episode",
            retention="reset per stage versus carry forward TRAIN sums and counts without replay",
        )
        protocol["limits"].update(
            resets=RECURRING_RESETS,
            steps=RECURRING_RESETS * MAX_STEPS,
            backups=2 * BACKUPS_PER_ARM,
            backups_per_method=BACKUPS_PER_ARM,
        )
    return protocol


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


def fit(
    traces: list[Trace],
    *,
    remember: bool,
    work: Work,
    guard: Callable[[], None],
    table: Table | None = None,
) -> Table:
    if not traces or any(trace.role != "train" or not trace.transitions for trace in traces):
        raise ValueError("reward-table fitting accepts only nonempty TRAIN traces")
    if table is None:
        table = {}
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


def _update_recurring(
    traces: list[Trace],
    table: Table,
    arm: Work,
    work: Work,
    guard: Callable[[], None],
) -> None:
    # Each controller has its own lifetime quota, even when its table is discarded.
    def check() -> None:
        guard()
        if arm.backups >= BACKUPS_PER_ARM:
            raise ValueError("recurring reward backup limit exhausted")

    before = arm.backups
    try:
        fit(traces, remember=True, work=arm, guard=check, table=table)
    finally:
        work.backups += arm.backups - before
    if arm.backups - before != sum(len(trace.transitions) for trace in traces):
        raise ValueError("recurring fit did not consume exactly the new TRAIN rows")


def _room_scores(episodes: list[dict[str, Any]], current: str, seen: set[str]) -> dict[str, Any]:
    rooms: dict[str, Any] = {}
    for row in episodes:
        context = row["context"]
        role = "current" if context == current else "old" if context in seen else "unseen"
        score = rooms.setdefault(context, {"role": role, "successes": 0, "total_return": 0.0})
        score["successes"] += int(row["total_return"] > 0)
        score["total_return"] += row["total_return"]
    return rooms


def _run_stages(
    recurring: bool,
    report: dict[str, Any],
    work: Work,
    arms: dict[str, Work],
    guard: Callable[[], None],
    play: Callable[[MiniGridKeyDoorLayout, str, str, Table | None], Trace],
) -> None:
    def evaluate(
        method: str, table: Table, layouts: tuple[MiniGridKeyDoorLayout, ...]
    ) -> list[dict[str, Any]]:
        begin = len(report["episodes"])
        # Pass detached action maps to the policy. No probe can teach the next stage.
        frozen = {key: actions.copy() for key, actions in table.items()}
        for layout in layouts:
            for cue in CUES:
                play(layout, cue, method, frozen)
        if frozen != table:
            raise ValueError("probe changed its frozen reward table")
        return report["episodes"][begin:]

    layouts = predefined_layouts()[:3]
    schedule = [(layouts[i],) for i in STAGE_ORDER] if recurring else [layouts]
    cumulative: Table = {}
    seen: set[str] = set()
    for stage, arrivals in enumerate(schedule, 1):
        context = arrivals[0].context
        results: dict[str, Any] = report["methods"]
        if recurring:
            results = {}
            report["stages"].append({"stage": stage, "context": context, "methods": results})
        train = [
            play(layout, cue, behavior, None)
            for layout in arrivals
            for cue in CUES
            for behavior in ("teacher", "flipped_teacher")
        ]
        rows = sum(len(trace.transitions) for trace in train)
        tables: dict[str, Table]
        if recurring:
            tables = {"current_only": {}, "cumulative": cumulative}
            for method, table in tables.items():
                _update_recurring(train, table, arms[method], work, guard)
        else:
            tables = {
                method: fit(train, remember=method == "remembered_cue", work=work, guard=guard)
                for method in METHODS
            }
        for method, table in tables.items():
            result: dict[str, Any] = {
                "entries": len(table),
                "state_actions": sum(len(actions) for actions in table.values()),
                "training_backups": rows,
            }
            results[method] = result
            observed = evaluate(method, table, layouts)
            result["successes"] = sum(row["total_return"] > 0 for row in observed)
            result["total_return"] = sum(row["total_return"] for row in observed)
            result["probe_calls"] = sum(row["native_steps_returned"] for row in observed)
            if recurring:
                result["rooms"] = _room_scores(observed, context, seen)
        seen.add(context)


def run(*, recurring: bool = False) -> dict[str, Any]:
    started = monotonic()
    memory = ProcessRssSampler(interval_seconds=0.01)
    work = Work()
    report: dict[str, Any] = {
        "status": "incomplete",
        "reason": None,
        "protocol": describe(recurring=recurring),
        "episodes": [],
        "methods": {},
    }

    limits = report["protocol"]["limits"]
    arms = {method: Work() for method in RECURRING_METHODS}
    if recurring:
        report["stages"] = []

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
        if work.resets_attempted >= limits["resets"]:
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
        if recurring:
            row["stage"] = len(report["stages"])
        report["episodes"].append(row)
        work.resets_attempted += 1
        trace: list[Transition] = []
        episode = MiniGridKeyDoor(layout, cue, seed, MAX_STEPS, role=role, episode_id=episode_id)
        work.resets_returned += 1
        try:
            with episode:
                teacher = CueKeyDoorTeacher() if training else None
                initial = episode.observation
                remembered = (
                    visible_cue(initial)[1] if not training and behavior != "memoryless" else None
                )
                while not episode.terminal:
                    guard()
                    if work.steps_attempted >= limits["steps"] or len(trace) >= MAX_STEPS:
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
        if (
            not row["closed"]
            or not (row["terminated"] or row["truncated"])
            or row["work_may_be_unobserved"]
            or row["native_steps_attempted"] != len(trace)
            or row["native_steps_returned"] != len(trace)
        ):
            raise ValueError("MiniGrid episode did not close with complete native work")
        row["status"] = "complete"
        return Trace(role, tuple(trace))

    try:
        with memory:
            _run_stages(recurring, report, work, arms, guard, play)
            if (
                work.resets_returned != limits["resets"]
                or work.closes_confirmed != limits["resets"]
                or work.backups != 2 * work.training_steps_returned
                or work.steps_attempted != work.steps_returned
                or work.steps_returned != work.policy_calls + work.teacher_calls
            ):
                raise ValueError("MiniGrid comparison work differed from its declared scope")
            guard()
            report["status"] = "complete"
    except Exception as error:
        report.update(status="incomplete", reason=f"{type(error).__name__}: {error}"[:512])
    if recurring:
        for method, arm in arms.items():
            probes = [
                row
                for row in report["episodes"]
                if row["controller"] == method and row["status"] == "complete"
            ]
            report["methods"][method] = {
                "training_backups": arm.backups,
                "completed_probes": len(probes),
                "successes": sum(row["total_return"] > 0 for row in probes),
                "total_return": sum(row["total_return"] for row in probes),
            }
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
    parser.add_argument(
        "--recurring", action="store_true", help="compare retention across A, B, C_train, A"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.describe:
        if args.output is not None:
            parser.error("--describe accepts no output path")
        print(json.dumps(describe(recurring=args.recurring), indent=2))
        return 0
    if args.output is None:
        parser.error("supply a new --output path")
    with args.output.open("x", encoding="utf8", newline="\n") as output:
        report = run(recurring=args.recurring)
        body = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if len(body.encode("utf8")) > MAX_REPORT:
            raise ValueError("MiniGrid report exceeds its fixed output limit")
        output.write(body)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
