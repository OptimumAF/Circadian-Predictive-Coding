"""Measure model exploitation and a causal fallback in LineNavigation."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from src.adapters import line_imagined_actor as actor
from src.core.line_dynamics import Observation
from src.shared.process_memory import ProcessRssSampler

ERROR_THRESHOLD = 0.25
MAX_REPORT_BYTES = 1024**2
METHODS = ("unrestricted", "causal_fallback", "direct_heuristic")


class ReversedActuator:
    """A bounded, deliberately wrong model of the public line coordinate."""

    def predict(self, state: Observation, action: int) -> Observation:
        position, goal = state
        return max(-1.0, min(1.0, position + (1 - 2 * action) * 0.5)), goal


def describe() -> dict[str, Any]:
    reference = actor.describe()
    return dict(
        protocol="line_actor_reversed_model_v1",
        train_model="x' = clip(x + (1 - 2a)*0.5, -1, 1); preserve goal",
        train_resets=reference["train_resets"],
        train_horizon=reference["horizon"],
        train_rounds=reference["rounds"],
        seed=reference["seed"],
        actor_rate=reference["actor_rate"],
        critic_rate=reference["critic_rate"],
        gamma=reference["discount"],
        lambda_trace=reference["trace"],
        development_resets=reference["development_resets"],
        max_development_steps_per_episode=reference["max_development_steps_per_episode"],
        development_methods=METHODS,
        fallback_after_actual_position_error=ERROR_THRESHOLD,
        fallback_rule="latch for the rest of the episode, use direct observable goal offset",
        max_training_steps=reference["max_training_steps_per_arm"],
        limits=dict(
            wall_seconds=actor.WALL_SECONDS,
            rss_bytes=actor.RSS_BYTES,
            report_bytes=MAX_REPORT_BYTES,
        ),
    )


def run() -> dict[str, Any]:
    work = actor._work()
    training: list[dict[str, Any]] = []
    result: dict[str, Any] = dict(
        protocol=describe(),
        status="incomplete",
        reason=None,
        train_work=work,
        train_rollouts=training,
        development={},
    )
    sampler = ProcessRssSampler()
    began = perf_counter()
    try:
        with sampler:

            def guard() -> None:
                if (
                    perf_counter() - began > actor.WALL_SECONDS
                    or sampler.snapshot().peak_bytes > actor.RSS_BYTES
                ):
                    raise ValueError("mismatch run exceeded its resource envelope")

            guard()
            model = ReversedActuator()
            policy = actor._ActorCritic()
            rng = np.random.default_rng(actor.SEED)
            actor._train_actor(policy, model, rng, work, training, guard)
            policy.freeze()
            result["policy"] = policy.snapshot()
            for method in METHODS:
                dev_work = actor._work()
                trials: list[dict[str, Any]] = []
                arm: dict[str, Any] = dict(work=dev_work, trials=trials)
                result["development"][method] = arm
                for start, goal in actor.CONTROL_CASES:
                    guard()
                    trial: dict[str, Any] = dict(
                        start=start,
                        goal=goal,
                        steps=[],
                        episode_return=0.0,
                        success=False,
                        termination="incomplete",
                    )
                    trials.append(trial)
                    actor._evaluate(
                        None if method == "direct_heuristic" else policy,
                        model,
                        trial,
                        dev_work,
                        guard,
                        fallback_after_error=ERROR_THRESHOLD
                        if method == "causal_fallback"
                        else None,
                    )
                rows = [row for trial in trials for row in trial["steps"]]
                arm["summary"] = dict(
                    successes=sum(trial["success"] for trial in trials),
                    return_total=sum(trial["episode_return"] for trial in trials),
                    false_goals=sum(row["false_goal"] for row in rows),
                    false_progress=sum(row["false_progress"] for row in rows),
                    maximum_error=max(row["error"] for row in rows),
                    mean_error=sum(row["error"] for row in rows) / len(rows),
                    fallback_episodes=sum(
                        trial.get("fallback_trigger_at") is not None for trial in trials
                    ),
                    fallback_actions=sum(trial.get("fallback_steps", 0) for trial in trials),
                    stalled_steps=sum(
                        row["actual"]["observation"][0] == row["before"][0] for row in rows
                    ),
                )
                if policy.snapshot() != result["policy"]:
                    raise ValueError("conducting development changed the frozen actor")
            sampler.sample()
            guard()
            result["status"] = "complete"
    except (ValueError, RuntimeError, FloatingPointError) as error:
        result["reason"] = f"{type(error).__name__}: {error}"
    finally:
        result["elapsed_seconds"] = perf_counter() - began
        try:
            result["process_rss"] = asdict(sampler.snapshot())
        except RuntimeError:
            result["process_rss"] = None
    return result


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true")
    mode.add_argument("--output", type=Path)
    options = parser.parse_args(argv)
    if options.describe:
        print(json.dumps(describe(), indent=2, allow_nan=False))
        return 0
    try:
        with options.output.open("xb") as output:
            report = run()
            raw = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
            if len(raw) > MAX_REPORT_BYTES:
                raise ValueError("model mismatch report exceeds one MiB")
            output.write(raw)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
