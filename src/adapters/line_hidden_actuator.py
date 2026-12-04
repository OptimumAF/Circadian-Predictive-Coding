"""Measure delayed actuator adaptation when the physical regime is withheld."""

from dataclasses import asdict
from math import isfinite
from time import perf_counter
from typing import Any

from src.adapters.line_actuator_adaptation import (
    ACTIONS,
    DEV_GOALS,
    ActuatorResidual,
    BoundActuatorPredictor,
    TransitionTarget,
    _environment,
    _target,
)
from src.adapters.line_actuator_cpc import (
    FAMILIES,
    NativeActuatorResidual,
    make_native_models,
    native_configuration,
    verify_matched_native_states,
)
from src.adapters.line_dynamics_demo import CONTROL_STEP_LIMIT, run_control_episode
from src.core.experience import LogicalClock
from src.core.learner_ports import TrainingUpdateFailed
from src.shared.process_memory import ProcessRssSampler

HIDDEN_PHASES = (0, 1, 0)
ARRIVALS = 8
FIXED_FEATURE = 0
CONTROLS = ("frozen", "last_arrived_gain")
WALL_SECONDS = 30
RSS_BYTES = 256 * 1024**2


def describe() -> dict[str, Any]:
    configuration = native_configuration()
    configuration["feature"] = "the original cue-0 encoding, constant across all phases"
    return dict(
        protocol_id="line_actuator_hidden_context_native_v1",
        methods=(*FAMILIES, *CONTROLS),
        physical_phases=HIDDEN_PHASES,
        learner_receives_physical_phase=False,
        updates_per_phase=ARRIVALS,
        train_goal=2,
        train_start=0,
        train_actions=ACTIONS,
        label_delay=1,
        train_recipe="one current TRAIN observation, used twice in one native update",
        replay_rows=0,
        development_goals=DEV_GOALS,
        development_arrival_counts=list(range(ARRIVALS + 1)),
        max_real_steps_per_episode=CONTROL_STEP_LIMIT,
        final_evaluation=False,
        native_configuration=configuration,
        host_limits=dict(wall_seconds=WALL_SECONDS, sampled_peak_rss_bytes=RSS_BYTES),
    )


def _success_latency(phase: dict[str, Any], name: str) -> dict[str, Any]:
    counts = [point["arms"][name]["goals_reached"] for point in phase["points"]]
    first = next((index for index, count in enumerate(counts) if count == len(DEV_GOALS)), None)
    return dict(
        before_labels=counts[0], after_all_labels=counts[-1], first_both_goals_arrival=first
    )


def _control_readout(
    gain: float, physical_phase: int, readout: dict[str, Any], work: dict[str, int]
) -> None:
    if not isfinite(gain):
        raise ValueError("hidden actuator gain must be finite")
    predictor = BoundActuatorPredictor(ActuatorResidual(gain), FIXED_FEATURE)
    readout.update(predicted_gain=gain, trials=[])
    for goal in DEV_GOALS:
        trial: dict[str, Any] = dict(goal=goal)
        readout["trials"].append(trial)
        environment = _environment(0, goal, physical_phase, work)
        # No actuator information is supplied to the hypothetical action set.
        # The existing planner checks the outcomes of both possible commands.
        run_control_episode(predictor, environment, work, trial, imagined_actions=lambda _: ACTIONS)
        steps = trial.pop("steps")
        trial.update(
            actual_steps=sum("observed" in step for step in steps),
            actions=[step["action"] for step in steps if "observed" in step],
            forecasts=sum(step["imagined_attempts"] for step in steps),
            false_progress=sum(step.get("false_imagined_progress", False) for step in steps),
            false_goal=sum(step.get("false_imagined_goal", False) for step in steps),
        )
    readout["goals_reached"] = sum(trial["success"] for trial in readout["trials"])


def _point(
    models: dict[str, NativeActuatorResidual],
    controls: dict[str, float],
    physical_phase: int,
    phase: dict[str, Any],
    count: int,
    clock: LogicalClock,
    work: dict[str, int],
) -> None:
    point: dict[str, Any] = dict(arrivals=count, tick=clock.now(), arms={})
    phase["points"].append(point)
    for name, model in models.items():
        result: dict[str, Any] = {}
        point["arms"][name] = result
        work["native_gain_attempts"] += 1
        gain = model.strength(FIXED_FEATURE)
        work["native_gain_returned"] += 1
        _control_readout(gain, physical_phase, result, work)
    for name, gain in controls.items():
        result = {}
        point["arms"][name] = result
        _control_readout(gain, physical_phase, result, work)


def run_demo() -> dict[str, Any]:
    work = dict.fromkeys(
        (
            "environment_attempts",
            "environments_returned",
            "train_steps_attempted",
            "train_steps_returned",
            "development_steps_attempted",
            "development_steps_returned",
            "forecasts_attempted",
            "forecasts_returned",
            "imagined_nodes_refused",
            "native_gain_attempts",
            "native_gain_returned",
            "rule_assignments",
        ),
        0,
    )
    arm_work = {
        name: dict(updates_attempted=0, updates_returned=0, exposures_returned=0)
        for name in FAMILIES
    }
    report: dict[str, Any] = dict(
        protocol=describe(),
        status="incomplete",
        reason=None,
        work=work,
        native_arms=arm_work,
        phases=[],
    )
    started = perf_counter()
    sampler = ProcessRssSampler()
    try:
        with sampler:

            def guard() -> None:
                if (
                    perf_counter() - started > WALL_SECONDS
                    or sampler.snapshot().peak_bytes > RSS_BYTES
                ):
                    raise ValueError("hidden-actuator resource budget exhausted")

            guard()
            models = make_native_models()
            verify_matched_native_states(
                {name: model.read_state() for name, model in models.items()}, 0
            )
            work["native_gain_attempts"] += 1
            initial = models["bp"].strength(FIXED_FEATURE)
            work["native_gain_returned"] += 1
            controls = dict.fromkeys(CONTROLS, initial)
            clock = LogicalClock()
            for index, physical_phase in enumerate(HIDDEN_PHASES):
                phase: dict[str, Any] = dict(
                    index=index, physical_phase=physical_phase, train=[], points=[]
                )
                report["phases"].append(phase)
                _point(models, controls, physical_phase, phase, 0, clock, work)
                for step in range(ARRIVALS):
                    guard()
                    tick = clock.now()
                    action = ACTIONS[step % len(ACTIONS)]
                    observation: dict[str, Any] = dict(feature_tick=tick, action=action, updates={})
                    phase["train"].append(observation)
                    hidden = _target(tick, physical_phase, action, work, "train")
                    clock.advance_to(tick + 1)
                    observation.update(label_tick=clock.now(), observed_gain=hidden.signed_effect)
                    arrived = TransitionTarget(tick, FIXED_FEATURE, hidden.signed_effect)
                    controls["last_arrived_gain"] = arrived.signed_effect
                    work["rule_assignments"] += 1
                    for name, model in models.items():
                        counter = arm_work[name]
                        receipt: dict[str, Any] = dict(returned=False)
                        observation["updates"][name] = receipt
                        counter["updates_attempted"] += 1
                        try:
                            model.update((arrived, arrived))
                        except TrainingUpdateFailed as error:
                            receipt["native_failure"] = dict(
                                definition=error.definition, work=error.work
                            )
                            raise
                        receipt.update(returned=True, native_training=model.last_training)
                        counter["updates_returned"] += 1
                        counter["exposures_returned"] += 2
                    _point(models, controls, physical_phase, phase, step + 1, clock, work)
                states = {name: model.read_state() for name, model in models.items()}
                verify_matched_native_states(states, (index + 1) * ARRIVALS)
                phase["native_states"] = states
                phase["summary"] = {
                    name: _success_latency(phase, name) for name in (*FAMILIES, *CONTROLS)
                }
            sampler.sample()
            guard()
            report["status"] = "complete"
    except (RuntimeError, ValueError, FloatingPointError) as error:
        report["reason"] = f"{type(error).__name__}: {error}"
    finally:
        report["elapsed_seconds"] = perf_counter() - started
        try:
            report["process_rss"] = asdict(sampler.snapshot())
        except RuntimeError:
            report["process_rss"] = None
    return report
