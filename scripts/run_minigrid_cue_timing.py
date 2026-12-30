"""Paired MiniGrid timing intervention and controlled cue-choice diagnostics (#609)."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from typing import Any

from scripts import run_minigrid_recurrent_transfer as base
from scripts.run_minigrid_cue_reward import CUES, MAX_STEPS, STAGE_ORDER, flipped_public_cue
from src.adapters.minigrid_cue_timing import TimingPolicy
from src.adapters.minigrid_return_gru import ReturnGRU, public_features
from src.core.minigrid_key_door import (
    MiniGridKeyDoorLayout,
    predefined_distinct_probe_layouts,
    predefined_layouts,
    predefined_probe_layouts,
)
from src.shared.process_memory import ProcessRssSampler

CLOCKS = ("ordinary", "repeat_blank")
RESETS = 68
REFERENCE_DIGEST = "209b86e3dd5f40bdef63ab07f0abd3a0b5ba1b23c8596924a2e864afa961fb01"
Row = dict[str, Any]
Frame = tuple[float, ...]


def describe() -> Row:
    config = base.describe()
    config.update(
        study="R4.2-609",
        arms=CLOCKS,
        probe_test="Final fit only. 20 unassisted A/B/C_train/E/F, 32 guided A/B/C_train/F.",
        intervention="Repeat the previous prediction without advancing the GRU on consecutive blank feature vectors.",
        guided="Forward until both lateral keys are visible. True or flipped initial cue. Release at the branch.",
    )
    config["limits"].update(resets=RESETS, steps=RESETS * MAX_STEPS)
    return config


class Probe:
    """Flip only the controller's first observation in the guided intervention."""

    def __init__(self, policy: TimingPolicy, flip: bool) -> None:
        self.policy = policy
        self.flip = flip
        self.initial = True

    def act(self, observation: Frame, hidden: Any) -> tuple[int, Any]:
        supplied = flipped_public_cue(observation) if self.initial and self.flip else observation
        self.initial = False
        return self.policy.act(supplied, hidden)


def _choice(trace: base.Trace, branch: int, flip: bool) -> tuple[int, bool]:
    # Use the actual visible colors for scoring after play, including swapped rooms.
    initial = trace[0][0]
    cue = public_features(flipped_public_cue(initial) if flip else initial)[:2]
    frame, action, _ = trace[branch]
    keys = public_features(frame)[2:6]
    if cue not in ((1, 0), (0, 1)) or {keys[:2], keys[2:]} != {(1, 0), (0, 1)}:
        raise ValueError("ambiguous public branch or initial cue")
    return action, action == (0 if cue == keys[:2] else 1)


def _diagnose(row: Row, trace: base.Trace, policy: TimingPolicy, flip: bool) -> tuple[Frame, ...]:
    branch = policy.branch_index
    guided = row["group"] == "guided"
    if len(policy.proposals) != len(trace) or len(policy.repeated) != len(trace):
        raise ValueError("policy trace length mismatch")
    if guided and (branch is None or branch != policy.guided_steps or branch < 1):
        raise ValueError("guided approach failed to reach a branch")
    n = policy.guided_steps
    if (not guided and (n or flip)) or row["actions"] != [2] * n + policy.proposals[n:]:
        raise ValueError("action intervention outside the guided prefix")
    row.update(
        proposals=policy.proposals,
        repeated_steps=[i for i, x in enumerate(policy.repeated) if x],
        guided_steps=n,
        overrides=sum(a != 2 for a in policy.proposals[:n]),
        branch_index=branch,
        early_turn=any(a in (0, 1) for a in row["actions"][:branch]),
        held_key=any(any(public_features(frame)[8:10]) for frame, _, _ in trace),
    )
    if branch is None:
        row.update(branch_action=None, matches_supplied_cue=None)
        return ()
    action, match = _choice(trace, branch, flip)
    row.update(branch_action=action, matches_supplied_cue=match)
    path = tuple(frame for frame, _, _ in trace[1 : branch + 1])
    if guided:
        row["approach_sha256"] = sha256(json.dumps(path, allow_nan=False).encode()).hexdigest()
    return path


def _probe(
    study: base.Study,
    model: ReturnGRU,
    layout: MiniGridKeyDoorLayout,
    cue: str,
    clock: str,
    group: str,
    flip: bool,
) -> tuple[Frame, ...]:
    policy = TimingPolicy(model, repeat_blank=clock == "repeat_blank", guided=group == "guided")
    count = len(study.rows)
    if count >= RESETS:
        raise ValueError("probe budget exhausted")
    try:
        trace = study.play(layout, cue, "recurrent", group, Probe(policy, flip))
    finally:
        if len(study.rows) > count:
            study.rows[-1].update(clock=clock, flipped=flip)
    return _diagnose(study.rows[-1], trace, policy, flip)


def _evaluate(study: base.Study, model: ReturnGRU) -> None:
    familiar = [(room, cue) for room in predefined_layouts()[:3] for cue in CUES]
    visual = list(zip(predefined_probe_layouts(), CUES, strict=True))
    moved = list(zip(predefined_distinct_probe_layouts(), CUES, strict=True))
    for room, cue in familiar + visual + moved:
        for clock in CLOCKS:
            _probe(study, model, room, cue, clock, "unassisted", False)
    # Compare exact public post-cue observations, not just approach lengths.
    for room, cue in familiar + moved:
        paths = [
            _probe(study, model, room, cue, clock, "guided", flip)
            for clock in CLOCKS
            for flip in (False, True)
        ]
        if not paths[0] or any(path != paths[0] for path in paths[1:]):
            raise ValueError("guided public paths differed before branch choice")


def _train(study: base.Study, model: ReturnGRU) -> None:
    train: list[base.Trace] = []
    for index in STAGE_ORDER:
        room = predefined_layouts()[index]
        stage: Row = {"room": room.context}
        study.stages.append(stage)
        for cue in CUES:
            for behavior in ("teacher", "flipped_teacher"):
                train.append(study.play(room, cue, behavior, "train"))
        study.guard()
        fit = model.fit(tuple(train), study.guard)
        stage.update(fit=fit, weights=model.digest())
        if (
            fit["updates"] != 96
            or fit["transitions"] != sum(map(len, train))
            or model.updates_attempted != model.updates
            or model.updates != len(study.stages) * 96
        ):
            raise ValueError("unexpected training budget")


def _scores(rows: list[Row]) -> Row:
    results: Row = {}
    for clock in CLOCKS:
        probes = [r for r in rows if r.get("clock") == clock]
        arm: Row = {}
        for group, flip, label, size in (
            ("unassisted", False, "familiar", 6),
            ("unassisted", False, "E", 2),
            ("unassisted", False, "F", 2),
            ("guided", False, "guided_true", 8),
            ("guided", True, "guided_flipped", 8),
        ):
            batch = [
                r
                for r in probes
                if r["group"] == group
                and r["flipped"] == flip
                and (
                    group == "guided"
                    or r["context"].split("-")[0] == label
                    or (label == "familiar" and r["context"] in ("A", "B", "C_train"))
                )
            ]
            if len(batch) != size:
                raise ValueError("missing comparison episodes")
            arm[label] = dict(
                episodes=size,
                successes=sum(r["total_return"] > 0 for r in batch),
                total_return=sum(r["total_return"] for r in batch),
                early_turns=sum(r["early_turn"] for r in batch),
                reached_branch=sum(r["branch_index"] is not None for r in batch),
                matches=sum(r["matches_supplied_cue"] is True for r in batch),
                held_key=sum(r["held_key"] for r in batch),
                overrides=sum(r["overrides"] for r in batch),
                repeats=sum(len(r["repeated_steps"]) for r in batch),
            )
        results[clock] = arm
    return results


def run() -> Row:
    started = monotonic()
    memory = ProcessRssSampler(interval_seconds=0.01)

    def guard() -> None:
        if (
            memory.sample() is None
            or memory.peak_bytes is None
            or memory.peak_bytes > base.MAX_RSS
            or monotonic() - started >= base.MAX_SECONDS
        ):
            raise RuntimeError("timing study exceeded resources or RSS unavailable")

    study = base.Study(guard)
    model = None
    report: Row = dict(
        status="incomplete", protocol=describe(), episodes=study.rows, stages=study.stages
    )
    try:
        with memory:
            guard()
            model = base._new_model()
            report.update(parameters=model.parameter_count, initial_weights=model.digest())
            _train(study, model)
            frozen = model.digest()
            report.update(weights=frozen, same_as_605=frozen == REFERENCE_DIGEST)
            _evaluate(study, model)
            w = study.work
            if not (
                w.resets_attempted == w.resets_returned == w.closes_confirmed == RESETS
                and w.steps_attempted == w.steps_returned == w.policy_calls + w.teacher_calls
                and model.updates == model.updates_attempted == base.UPDATES
                and model.digest() == frozen
            ):
                raise ValueError("incomplete work or changed weights")
            scores = _scores(study.rows)
            guard()
        guard()
        repeated = sum(len(r.get("repeated_steps", ())) for r in study.rows)
        report.update(scores=scores, status="complete", gru_calls=w.policy_calls - repeated)
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"[:512]
    report.update(
        work=asdict(study.work),
        updates=model.updates if model else 0,
        updates_attempted=model.updates_attempted if model else 0,
        process_rss=asdict(memory.snapshot()) if memory.peak_bytes is not None else None,
        elapsed_seconds=monotonic() - started,
    )
    if report["status"] == "complete" and report["elapsed_seconds"] >= base.MAX_SECONDS:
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
        if len(body.encode("utf8")) > base.MAX_REPORT:
            raise ValueError("timing study output budget exceeded")
        output.write(body)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
