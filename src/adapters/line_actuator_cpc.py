"""Native continuous learners behind the fixed actuator gain prediction port."""

from dataclasses import asdict
from hashlib import sha256
from typing import Any

import numpy as np

from src.adapters.continuous_learnability_modes import FAMILIES, ContinuousLearner
from src.adapters.numpy_continuous_bc import ContinuousBCPolicy, NumpyContinuousBCLearner
from src.adapters.numpy_continuous_pc import (
    ContinuousPCPolicy,
    ContinuousPCSnapshot,
    NumpyContinuousPCLearner,
)
from src.core.continuous_demonstration import ContinuousActionSpec
from src.core.coupled_circadian_predictive_coding import CoupledCircadianConfig
from src.adapters.line_actuator_adaptation import TransitionTarget

SEED = 17
HIDDEN_DIM = 4
LEARNING_RATE = 0.1
INFERENCE_STEPS = 4
INFERENCE_RATE = 0.05
SPEC = ContinuousActionSpec(1, ("signed-actuator-gain",), (-1.0,), (1.0,))


def native_configuration() -> dict[str, Any]:
    return dict(
        seed=SEED,
        architecture=[1, HIDDEN_DIM, 1],
        feature="public cue mapped to -1 or +1",
        target="observed signed physical gain",
        learning_rate=LEARNING_RATE,
        momentum=0.0,
        inference_steps=INFERENCE_STEPS,
        inference_learning_rate=INFERENCE_RATE,
        pc_precision=1.0,
        active_gate=asdict(CoupledCircadianConfig()),
        neutral_gate=asdict(CoupledCircadianConfig.matched_pc_control()),
    )


def _features(cues) -> np.ndarray:
    return np.asarray([[2.0 * cue - 1.0] for cue in cues], dtype=np.float64)


class NativeActuatorResidual:
    def __init__(self, learner: ContinuousLearner) -> None:
        self.learner = learner
        self.last_training: dict[str, Any] | None = None

    def strength(self, cue: int) -> float:
        return float(self.learner.predict(_features((cue,)))[0, 0])

    def update(self, rows: tuple[TransitionTarget, TransitionTarget]) -> "NativeActuatorResidual":
        features = _features(row.cue for row in rows)
        targets = np.asarray([[row.signed_effect] for row in rows], dtype=np.float64)
        if isinstance(self.learner, NumpyContinuousPCLearner):
            result = self.learner.train_batch_with_work(features, targets)
            self.last_training = asdict(result)
        else:
            result_bp = self.learner.train_batch(features, targets)
            self.last_training = dict(
                diagnostic=asdict(result_bp),
                task_loss=result_bp.value,
                work=dict(gradient_evaluations_completed=1, parameter_proposals_completed=1),
            )
        return self

    def read_state(self) -> dict[str, Any]:
        state = self.learner.snapshot_state()
        wake = state.wake_state if isinstance(state, ContinuousPCSnapshot) else None
        return dict(
            parameters_sha256=sha256(b"".join(a.tobytes() for a in state.parameters)).hexdigest(),
            velocity_sha256=sha256(b"".join(a.tobytes() for a in state.velocity)).hexdigest(),
            completed_updates=state.completed_updates,
            training_examples=state.training_examples,
            wake=None
            if wake is None
            else dict(
                updates=wake.wake_updates,
                chemistry=wake.chemical_state.tolist(),
                gates=wake.plasticity_state.tolist(),
            ),
        )


def make_native_models() -> dict[str, NativeActuatorResidual]:
    base = ContinuousBCPolicy(
        SPEC, hidden_dim=HIDDEN_DIM, seed=SEED, learning_rate=LEARNING_RATE, momentum=0.0
    )
    source = NumpyContinuousBCLearner(base)
    initial = source.snapshot_state().parameters
    models = {"bp": NativeActuatorResidual(source)}
    for family, circadian in (
        ("pc", None),
        ("neutral-cpc", CoupledCircadianConfig.matched_pc_control()),
        ("active-cpc", CoupledCircadianConfig()),
    ):
        policy = ContinuousPCPolicy(
            base,
            inference_steps=INFERENCE_STEPS,
            inference_learning_rate=INFERENCE_RATE,
            circadian=circadian,
        )
        learner = NumpyContinuousPCLearner(policy, initial_parameters=initial)
        models[family] = NativeActuatorResidual(learner)
    return models


def verify_matched_native_states(states: dict[str, dict[str, Any]], updates: int) -> None:
    if tuple(states) != FAMILIES:
        raise ValueError("native actuator family roster changed")
    for name, state in states.items():
        if state["completed_updates"] != updates or state["training_examples"] != 2 * updates:
            raise ValueError("native actuator model counters disagree with causal updates")
        expected_wake = name in ("neutral-cpc", "active-cpc")
        wake = state["wake"]
        if (wake is not None) != expected_wake or expected_wake and wake["updates"] != updates:
            raise ValueError("native actuator wake counters disagree with causal updates")
    for key in ("parameters_sha256", "velocity_sha256"):
        if states["pc"][key] != states["neutral-cpc"][key]:
            raise ValueError("neutral CPC diverged from matched bare PC")
        if updates == 0 and len({state[key] for state in states.values()}) != 1:
            raise ValueError("native actuator implementations did not start from the same state")
