"""Matched conventional residual updates under recurring public actuator settings."""

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any, Protocol

from src.adapters.line_dynamics_demo import run_control_episode
from src.core.experience import LogicalClock
from src.core.line_navigation import LineNavigation, LineStep
from src.core.learner_ports import TrainingUpdateFailed

ACTIONS = (0, 1)
PHASE_CUES = (0, 1, 0, 1)
PHASE_UPDATES = 4
LEARNING_RATE = 0.25
METHODS = ("frozen", "current_twice", "opposite_cue_replay")
DEV_GOALS = (-1, 1)
State = tuple[float, float]


class ActuatorLine(LineNavigation):
    """The public command setting changes the mapping, not the physics."""

    def __init__(self, start: int, goal: int, cue: int) -> None:
        if type(cue) is not int or cue not in ACTIONS:
            raise ValueError("actuator cue must be native integer 0 or 1")
        super().__init__(start, goal)
        self._cue = cue

    @property
    def legal_actions(self) -> tuple[int, ...]:
        return tuple(sorted(action ^ self._cue for action in super().legal_actions))

    def step(self, action: int) -> LineStep:
        if type(action) is not int or action not in self.legal_actions:
            raise ValueError("actuator command must be legal before stepping")
        return super().step(action ^ self._cue)


@dataclass(frozen=True)
class TransitionTarget:
    feature_tick: int
    cue: int
    signed_effect: float


@dataclass(frozen=True)
class ActuatorResidual:
    shared: float
    cue_offset: float = 0.0

    def read_state(self) -> dict[str, float]:
        return asdict(self)

    def strength(self, cue: int) -> float:
        return self.shared + self.cue_offset * cue

    def update(self, rows: tuple[TransitionTarget, TransitionTarget]) -> "ActuatorResidual":
        errors = [self.strength(row.cue) - row.signed_effect for row in rows]
        shared_gradient = sum(errors) / 2.0
        cue_gradient = sum(error * row.cue for error, row in zip(errors, rows, strict=True)) / 2.0
        result = ActuatorResidual(
            self.shared - LEARNING_RATE * shared_gradient,
            self.cue_offset - LEARNING_RATE * cue_gradient,
        )
        if not isfinite(result.shared) or not isfinite(result.cue_offset):
            raise ValueError("actuator residual update is nonfinite")
        return result


class GainPredictor(Protocol):
    def strength(self, cue: int) -> float: ...


@dataclass(frozen=True)
class BoundActuatorPredictor:
    residual: GainPredictor
    cue: int

    def predict(self, state: State, action: int) -> State:
        gain = max(-1.0, min(1.0, self.residual.strength(self.cue)))
        return state[0] + (action - 0.5) * gain, state[1]


def describe(*, native: bool = False) -> dict[str, Any]:
    if type(native) is not bool:
        raise ValueError("native actuator mode requires an exact boolean")
    protocol: dict[str, Any] = dict(
        protocol_id="line_actuator_recurring_residual_replay_v1",
        methods=METHODS,
        train_goal=2,
        calibration_cue=0,
        calibration_actions=ACTIONS,
        phase_cues=PHASE_CUES,
        updates_per_phase=PHASE_UPDATES,
        learning_rate=LEARNING_RATE,
        label_delay=1,
        replay_max_entries=2,
        prediction="shared scale plus one public cue residual times signed command",
        update="one mean squared-error gradient over two rows per learning arm",
        development_goals=DEV_GOALS,
        development_start=0,
        final_evaluation=False,
    )
    if native:
        from src.adapters.line_actuator_cpc import FAMILIES, native_configuration

        protocol.pop("calibration_cue")
        protocol.pop("calibration_actions")
        protocol.pop("learning_rate")
        protocol.update(
            protocol_id="line_actuator_matched_native_wake_v1",
            methods=FAMILIES,
            prediction="existing continuous native gain predictor with one public cue",
            update="same current plus prior opposite-cue target for all learners",
            native_configuration=native_configuration(),
        )
    return protocol


def _environment(start: int, goal: int, cue: int, work: dict[str, int]) -> ActuatorLine:
    work["environment_attempts"] += 1
    env = ActuatorLine(start, goal, cue)
    work["environments_returned"] += 1
    return env


def _target(tick: int, cue: int, action: int, work: dict[str, int], scope: str) -> TransitionTarget:
    env = _environment(0, 2, cue, work)
    before = env.observation
    work[scope + "_steps_attempted"] += 1
    observed = env.step(action).observation
    work[scope + "_steps_returned"] += 1
    return TransitionTarget(tick, cue, (observed[0] - before[0]) / (action - 0.5))


def _development(models, work, phase):
    for name, residual in models.items():
        readouts: dict[int, Any] = {}
        phase["development"][name] = readouts
        for cue in ACTIONS:
            predictor = BoundActuatorPredictor(residual, cue)
            readout: dict[str, Any] = dict(
                predicted_gain=residual.strength(cue), responses=[], trials=[]
            )
            readouts[cue] = readout
            for action in ACTIONS:
                env = _environment(0, DEV_GOALS[action], cue, work)
                before = env.observation
                work["validation_forecasts_attempted"] += 1
                prediction = predictor.predict(before, action)
                work["validation_forecasts_returned"] += 1
                work["development_steps_attempted"] += 1
                actual = env.step(action)
                work["development_steps_returned"] += 1
                predicted_motion = prediction[0] - before[0]
                observed_motion = actual.observation[0] - before[0]
                readout["responses"].append(
                    dict(
                        action=action,
                        predicted=prediction,
                        observed=actual.observation,
                        direction_correct=predicted_motion * observed_motion > 0,
                    )
                )
            for goal in DEV_GOALS:
                trial: dict[str, Any] = dict(goal=goal)
                readout["trials"].append(trial)
                env = _environment(0, goal, cue, work)
                # Beyond the actual root, the learner must infer the actuator effect.
                # Both command branches are eligible until their forecast is checked.
                run_control_episode(predictor, env, work, trial, imagined_actions=lambda _: ACTIONS)
            readout["directions_correct"] = sum(
                row["direction_correct"] for row in readout["responses"]
            )
            readout["goals_reached"] = sum(row["success"] for row in readout["trials"])


def run_demo(*, native: bool = False) -> dict[str, Any]:
    protocol = describe(native=native)
    methods = protocol["methods"]
    replay_methods = methods if native else ("opposite_cue_replay",)
    work = dict.fromkeys(
        (
            "environment_attempts",
            "environments_returned",
            "calibration_steps_attempted",
            "calibration_steps_returned",
            "train_steps_attempted",
            "train_steps_returned",
            "development_steps_attempted",
            "development_steps_returned",
            "forecasts_attempted",
            "forecasts_returned",
            "imagined_nodes_refused",
            "validation_forecasts_attempted",
            "validation_forecasts_returned",
            "train_forecasts_attempted",
            "train_forecasts_returned",
        ),
        0,
    )
    work_by_arm = {
        name: dict(updates_attempted=0, updates_returned=0, exposures_returned=0, replay_rows=0)
        for name in methods
    }
    report: dict[str, Any] = dict(
        protocol=protocol,
        status="incomplete",
        reason=None,
        phases=[],
        work=work,
        arms=work_by_arm,
        calibration=None,
        replay_peak_entries=0,
    )
    try:
        models: dict[str, Any]
        if native:
            from src.adapters.line_actuator_cpc import (
                make_native_models,
                verify_matched_native_states,
            )

            models = make_native_models()
            report["initial_native_states"] = {
                name: model.read_state() for name, model in models.items()
            }
            verify_matched_native_states(report["initial_native_states"], 0)
        else:
            calibration = [_target(0, 0, action, work, "calibration") for action in ACTIONS]
            initial = ActuatorResidual(sum(target.signed_effect for target in calibration) / 2)
            report["calibration"] = dict(
                rows=[asdict(target) for target in calibration], initial=asdict(initial)
            )
            models = dict.fromkeys(METHODS, initial)
        replay: dict[int, TransitionTarget] = {}
        clock = LogicalClock()
        for index, cue in enumerate(PHASE_CUES):
            phase: dict[str, Any] = dict(index=index, cue=cue, train=[], development={})
            report["phases"].append(phase)
            for step in range(PHASE_UPDATES):
                tick = clock.now()
                action = ACTIONS[step % 2]
                row: dict[str, Any] = dict(
                    feature_tick=tick, action=action, label_tick=None, predictions={}, updates={}
                )
                phase["train"].append(row)
                for name, model in models.items():
                    work["train_forecasts_attempted"] += 1
                    row["predictions"][name] = model.strength(cue)
                    work["train_forecasts_returned"] += 1
                hidden_target = _target(tick, cue, action, work, "train")
                clock.advance_to(tick + 1)
                row.update(label_tick=clock.now(), observed_gain=hidden_target.signed_effect)
                prior = replay.get(1 - cue)
                for name in methods:
                    if name == "frozen":
                        continue
                    second = (
                        prior if name in replay_methods and prior is not None else hidden_target
                    )
                    if second is not hidden_target and second.feature_tick >= tick:
                        raise ValueError(
                            "replay target was not present before the current observation"
                        )
                    receipt: dict[str, Any] = dict(
                        second_row_tick=second.feature_tick,
                        replayed=second is not hidden_target,
                        returned=False,
                    )
                    row["updates"][name] = receipt
                    counters = work_by_arm[name]
                    counters["updates_attempted"] += 1
                    try:
                        models[name] = models[name].update((hidden_target, second))
                    except TrainingUpdateFailed as error:
                        receipt["native_failure"] = dict(
                            definition=error.definition, work=error.work
                        )
                        raise
                    if native:
                        receipt["native_training"] = models[name].last_training
                    receipt["returned"] = True
                    counters["updates_returned"] += 1
                    counters["exposures_returned"] += 2
                    counters["replay_rows"] += int(second is not hidden_target)
                replay[cue] = hidden_target
                report["replay_peak_entries"] = max(report["replay_peak_entries"], len(replay))
            if native:
                states = {name: model.read_state() for name, model in models.items()}
                phase["native_states"] = states
                verify_matched_native_states(states, (index + 1) * PHASE_UPDATES)
                _development(models, work, phase)
                if states != {name: model.read_state() for name, model in models.items()}:
                    raise ValueError("actuator development changed live native state")
            else:
                _development(models, work, phase)
                phase["weights"] = {name: model.read_state() for name, model in models.items()}
        report["status"] = "complete"
    except (RuntimeError, ValueError, FloatingPointError) as error:
        report["reason"] = f"{type(error).__name__}: {error}"
    return report
