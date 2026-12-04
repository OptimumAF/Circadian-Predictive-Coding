"""Compare matched circuit update rates on held-out delayed instructions."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from src.adapters import line_sensorimotor as line
from src.core.coupled_energy import Array
from src.shared.process_memory import ProcessRssSampler

ALPHAS = {
    "uniform": (0.625,) * 8,
    "slow_cue_units": (1.0, 1.0, 0.25, 0.25, 0.25, 0.25, 1.0, 1.0),
    "slow_other_units": (0.25, 0.25, 1.0, 1.0, 1.0, 1.0, 0.25, 0.25),
}
DELAYS = (8, 12, 16)
DEV = tuple((start, goal, delay) for delay in DELAYS for start in (-1, 1) for goal in (-2, 2))
MAX_BYTES = 1024**2


def describe() -> dict[str, Any]:
    return dict(
        protocol="line_delayed_cue_timescales_v1",
        wiring="structured",
        update_rates=ALPHAS,
        recurrence="(1-alpha)*previous + alpha*tanh(sensory + recurrent)",
        ridge=line.RIDGE,
        train_cases=line.TRAIN,
        development_cases=DEV,
        diagnostic="opposite public goal signs, start 0, one pair per development delay",
        max_actions=line.LIMIT,
        limits=dict(
            wall_seconds=line.WALL, sampled_peak_rss_bytes=line.RSS, report_bytes=MAX_BYTES
        ),
    )


@dataclass(frozen=True)
class TimescaleCircuit(line.FixedCircuit):
    rates: tuple[float, ...]
    stats: dict[str, Any]
    _alpha: Array = field(init=False, repr=False)
    _retained: Array = field(init=False, repr=False)

    def __post_init__(self) -> None:
        alpha = np.array(self.rates, dtype=np.float64)
        if (
            alpha.shape != (line.INTEGRATORS,)
            or not np.isfinite(alpha).all()
            or np.any(alpha <= 0.0)
            or np.any(alpha > 1.0)
        ):
            raise ValueError("every integration unit requires a finite rate in (0, 1]")
        retained = 1.0 - alpha
        alpha.setflags(write=False)
        retained.setflags(write=False)
        object.__setattr__(self, "_alpha", alpha)
        object.__setattr__(self, "_retained", retained)

    def advance(self, observation: line.Observation, state: Array) -> tuple[Array, Array]:
        self.stats["integration_attempts"] += 1
        signals = np.tanh(np.asarray(observation, dtype=np.float64)) @ self.sensory
        next_state = self._retained * state + self._alpha * np.tanh(
            signals + state @ self.recurrent
        )
        peak = float(np.max(np.abs(next_state)))
        if not np.isfinite(peak) or peak > 1.0:
            raise ValueError("integration state escaped the finite tanh bounds")
        self.stats["maximum_absolute_state"] = max(self.stats["maximum_absolute_state"], peak)
        self.stats["integration_returns"] += 1
        return next_state, np.tanh(next_state @ self.command)


def run() -> dict[str, Any]:
    work = dict.fromkeys(
        (
            "teacher_steps_attempted",
            "teacher_steps_returned",
            "training_circuit_ticks",
            "development_circuit_ticks",
            "diagnostic_circuit_ticks",
            "development_steps_attempted",
            "development_steps_returned",
            "fit_attempts",
            "fits_returned",
            "fit_rows_attempted",
            "fit_rows_returned",
        ),
        0,
    )
    result: dict[str, Any] = dict(
        protocol=describe(), status="incomplete", reason=None, arms={}, work=work
    )
    sampler = ProcessRssSampler()
    began = perf_counter()
    try:
        with sampler:

            def guard() -> None:
                if perf_counter() - began > line.WALL or sampler.snapshot().peak_bytes > line.RSS:
                    raise ValueError("timescale comparison exhausted its resource budget")

            guard()
            episodes = [line._teacher_episode(*case, work) for case in line.TRAIN]
            sensory, matrices, command = line._wiring()
            recurrence = matrices["structured"]
            fitted: dict[str, tuple[Array, TimescaleCircuit]] = {}
            for name, rates in ALPHAS.items():
                guard()
                arm: dict[str, Any] = dict(
                    integration_attempts=0,
                    integration_returns=0,
                    maximum_absolute_state=0.0,
                    development=[],
                    cue_sensitivity={},
                )
                result["arms"][name] = arm
                circuit = TimescaleCircuit(sensory, recurrence, command, rates, arm)
                weights, loss = line._fit(episodes, circuit, work)
                fitted[name] = weights, circuit
                arm.update(motor_weights=weights.tolist(), training_mse=loss)

            for name, (weights, circuit) in fitted.items():
                arm = result["arms"][name]
                for start, goal, delay in DEV:
                    guard()
                    episode = dict(start=start, goal=goal, delay=delay)
                    arm["development"].append(episode)
                    line._closed_loop(
                        start,
                        goal,
                        delay,
                        circuit,
                        weights,
                        episode,
                        work,
                    )
                for delay in DELAYS:
                    guard()
                    scores = []
                    for sign in (-2, 2):
                        state = circuit.reset()
                        intent = np.zeros(line.COMMANDS, dtype=np.float64)
                        for observation in line._preamble(0, sign, delay):
                            work["diagnostic_circuit_ticks"] += 1
                            state, intent = circuit.advance(observation, state)
                        scores.append(float(np.append(intent, 1.0) @ weights))
                    arm["cue_sensitivity"][delay] = dict(
                        scores=scores, positive_minus_negative=scores[1] - scores[0]
                    )
                arm["summary"] = {}
                for delay in DELAYS:
                    cases = [case for case in arm["development"] if case["delay"] == delay]
                    arm["summary"][delay] = dict(
                        successes=sum(case["success"] for case in cases),
                        time_limited=sum(case["termination"] == "action_limit" for case in cases),
                        stalled_steps=sum(
                            action["position"] == previous[0]
                            for case in cases
                            for action, previous in zip(
                                case["actions"], case["public"][delay:], strict=True
                            )
                        ),
                        real_steps=sum(len(case["actions"]) for case in cases),
                        return_total=sum(case["episode_return"] for case in cases),
                    )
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
            if len(raw) > MAX_BYTES:
                raise ValueError("timescale report exceeds one MiB")
            output.write(raw)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
