"""A functional delayed-cue circuit with a fitted motor readout."""

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any, Protocol

import numpy as np

from src.core.coupled_energy import Array
from src.core.line_navigation import LineNavigation
from src.shared.process_memory import ProcessRssSampler

METHODS = ("structured", "rewired", "dense", "no_recurrence")
TRAIN = tuple((0, goal, delay) for goal in (-2, 2) for delay in (1, 2, 3))
DEV = tuple((start, goal, delay) for start in (-1, 1) for goal in (-2, 2) for delay in (4, 6))
SEED = 28
RIDGE = 0.01
INTEGRATORS = 8
COMMANDS = 4
LIMIT = 6
WALL = 20
RSS = 256 * 1024**2
Observation = tuple[float, float, float]
TeacherEpisode = tuple[tuple[Observation, int | None], ...]


def describe(*, official_ncp: bool = False) -> dict[str, Any]:
    protocol = dict(
        protocol_id="line_functional_sensorimotor_reference_v1",
        fidelity="functional numerical sensorimotor circuit",
        time_unit="one simulator observation, including passive delay ticks",
        inputs=(
            "normalized position",
            "one initial signed instruction",
            "last observed displacement",
        ),
        activations="fixed tanh sensory, recurrent integration and command functions",
        units=dict(sensory=3, integration=INTEGRATORS, command=COMMANDS, motor=1),
        trained_parameters="one ridge motor score with unpenalized bias",
        ridge=RIDGE,
        seed=SEED,
        methods=METHODS,
        train_cases=TRAIN,
        development_cases=DEV,
        final_evaluation=False,
        max_actions_per_episode=LIMIT,
        host_limits=dict(wall_seconds=WALL, sampled_peak_rss_bytes=RSS),
    )

    if official_ncp:
        from src.adapters.line_sensorimotor_ncp import native_description

        protocol.update(
            protocol_id="line_official_ltc_ncp_reference_v1",
            methods=("official_ncp",),
            activations="official fixed LTC NCP with frozen native parameters",
            units=dict(sensory=3, integration=4, command=4, native_motor=4, fitted_motor=1),
            native=native_description(),
            host_limits=dict(wall_seconds=30, sampled_peak_rss_bytes=512 * 1024**2),
        )
    return protocol


class Circuit(Protocol):
    def reset(self) -> Array: ...
    def advance(self, observation: Observation, state: Array) -> tuple[Array, Array]: ...
    def receipt(self, weights: Array) -> dict[str, Any]: ...


@dataclass(frozen=True)
class FixedCircuit:
    sensory: Array
    recurrent: Array
    command: Array

    def reset(self) -> Array:
        return np.zeros(INTEGRATORS)

    def advance(self, observation: Observation, state: Array) -> tuple[Array, Array]:
        return _enter(observation, state, self.sensory, self.recurrent, self.command)

    def receipt(self, weights: Array) -> dict[str, Any]:
        matrix = self.recurrent
        return dict(
            recurrent_edges=int(np.count_nonzero(matrix)),
            sensory_edges=int(np.count_nonzero(self.sensory)),
            command_edges=int(np.count_nonzero(self.command)),
            recurrent_row_l1=np.abs(matrix).sum(axis=1).tolist(),
            recurrent_column_l1=np.abs(matrix).sum(axis=0).tolist(),
            stored_dense_array_bytes=self.sensory.nbytes
            + matrix.nbytes
            + self.command.nbytes
            + weights.nbytes,
        )


def _wiring() -> tuple[Array, dict[str, Array], Array]:
    index = np.arange(INTEGRATORS)
    sensory = np.zeros((3, INTEGRATORS))
    sensory[[0, 0, 1, 1, 1, 1, 2, 2], index] = [0.6, -0.6, 1.0, -1.0, 0.8, -0.8, 0.5, -0.5]
    structured = 0.72 * np.eye(INTEGRATORS)
    structured[index, (index + 1) % INTEGRATORS] = 0.12
    rng = np.random.default_rng(SEED)
    rewired = structured[rng.permutation(INTEGRATORS)][:, rng.permutation(INTEGRATORS)]
    dense = rng.uniform(-1.0, 1.0, structured.shape)
    dense *= 0.84 / np.abs(dense).sum(axis=1, keepdims=True)
    recurrent = dict(
        structured=structured,
        rewired=rewired,
        dense=dense,
        no_recurrence=np.zeros_like(structured),
    )
    command = np.concatenate((np.eye(COMMANDS), 0.35 * np.eye(COMMANDS)), axis=0)
    for matrix in (sensory, *recurrent.values(), command):
        matrix.setflags(write=False)
    return sensory, recurrent, command


def _enter(
    observation: Observation, state: Array, sensory: Array, recurrent: Array, command: Array
) -> tuple[Array, Array]:
    inputs = np.tanh(np.asarray(observation, dtype=np.float64))
    integrated = np.tanh(inputs @ sensory + state @ recurrent)
    return integrated, np.tanh(integrated @ command)


def _preamble(start: int, goal: int, delay: int) -> list[Observation]:
    # This sign is the entire public cue. The absolute simulator goal remains private.
    return [(start / 2, float(goal > 0) * 2 - 1, 0.0), *[(start / 2, 0.0, 0.0)] * delay]


def _teacher_episode(start: int, goal: int, delay: int, work: dict[str, int]) -> TeacherEpisode:
    env = LineNavigation(start, goal)
    prefix = _preamble(start, goal, delay)
    rows: list[tuple[Observation, int | None]] = [(item, None) for item in prefix[:-1]]
    before = prefix[-1]
    for _ in range(LIMIT):
        action = int(env.observation[0] < env.observation[1])
        rows.append((before, action))
        work["teacher_steps_attempted"] += 1
        returned = env.step(action)
        work["teacher_steps_returned"] += 1
        if returned.terminal:
            return tuple(rows)
        position = returned.observation[0]
        before = position, 0.0, position - before[0]
    raise ValueError("fixed teacher did not reach the TRAIN goal")


def _fit(
    episodes: list[TeacherEpisode],
    circuit: Circuit,
    work: dict[str, int],
) -> tuple[Array, float]:
    features = []
    targets = []
    for episode in episodes:
        h = circuit.reset()
        for public, action in episode:
            work["training_circuit_ticks"] += 1
            h, intent = circuit.advance(public, h)
            if action is not None:
                features.append([*intent, 1.0])
                targets.append(2 * action - 1)
    encoded = np.asarray(features)
    penalty = np.diag([RIDGE] * COMMANDS + [0.0])
    work["fit_attempts"] += 1
    work["fit_rows_attempted"] += len(encoded)
    try:
        weights = np.linalg.solve(encoded.T @ encoded + penalty, encoded.T @ targets)
    except np.linalg.LinAlgError as error:
        raise ValueError("sensorimotor readout fit is singular") from error
    if not np.isfinite(weights).all():
        raise ValueError("sensorimotor readout fit is nonfinite")
    work["fit_rows_returned"] += len(encoded)
    work["fits_returned"] += 1
    weights.setflags(write=False)
    return weights, float(np.mean((encoded @ weights - targets) ** 2))


def _closed_loop(
    start: int,
    goal: int,
    delay: int,
    circuit: Circuit,
    weights: Array,
    trace: dict[str, Any],
    work: dict[str, int],
) -> None:
    env = LineNavigation(start, goal)
    prefix = _preamble(start, goal, delay)
    trace.update(
        public=prefix.copy(),
        actions=[],
        success=False,
        episode_return=0.0,
        termination="incomplete",
    )
    h = circuit.reset()
    intent = np.zeros(COMMANDS)
    for public in prefix:
        work["development_circuit_ticks"] += 1
        h, intent = circuit.advance(public, h)
    for _ in range(LIMIT):
        score = float(np.append(intent, 1.0) @ weights)
        preferred = int(score > 0.0)
        legal = env.legal_actions
        action = preferred if preferred in legal else legal[0]
        row: dict[str, Any] = dict(score=score, preferred=preferred, action=action)
        trace["actions"].append(row)
        position = env.observation[0]
        work["development_steps_attempted"] += 1
        result = env.step(action)
        work["development_steps_returned"] += 1
        row.update(position=result.observation[0], reward=result.reward, terminal=result.terminal)
        trace["episode_return"] += result.reward
        if result.terminal:
            trace.update(success=True, termination="goal")
            return
        if len(trace["actions"]) < LIMIT:
            observed = result.observation[0], 0.0, result.observation[0] - position
            trace["public"].append(observed)
            work["development_circuit_ticks"] += 1
            h, intent = circuit.advance(observed, h)
    trace["termination"] = "action_limit"


def run_demo(*, official_ncp: bool = False) -> dict[str, Any]:
    protocol = describe(official_ncp=official_ncp)
    limits = protocol["host_limits"]
    work = dict.fromkeys(
        (
            "teacher_steps_attempted",
            "teacher_steps_returned",
            "training_circuit_ticks",
            "development_circuit_ticks",
            "development_steps_attempted",
            "development_steps_returned",
            "fit_attempts",
            "fits_returned",
            "fit_rows_attempted",
            "fit_rows_returned",
        ),
        0,
    )
    report: dict[str, Any] = dict(
        protocol=protocol, status="incomplete", reason=None, arms={}, work=work
    )
    sampler = ProcessRssSampler()
    started = perf_counter()
    try:
        with sampler:

            def guard() -> None:
                if (
                    perf_counter() - started > limits["wall_seconds"]
                    or sampler.snapshot().peak_bytes > limits["sampled_peak_rss_bytes"]
                ):
                    raise ValueError("sensorimotor resource budget exhausted")

            guard()
            circuits: dict[str, Circuit]
            if official_ncp:
                from src.adapters.line_sensorimotor_ncp import NativeNcpCircuit

                circuits = {"official_ncp": NativeNcpCircuit()}
            else:
                sensory, recurrent, command = _wiring()
                circuits = {
                    name: FixedCircuit(sensory, matrix, command)
                    for name, matrix in recurrent.items()
                }
            episodes = [_teacher_episode(*case, work) for case in TRAIN]
            motors = {}
            for name, circuit in circuits.items():
                guard()
                weights, mse = _fit(episodes, circuit, work)
                motors[name] = weights
                report["arms"][name] = dict(
                    **circuit.receipt(weights),
                    motor_weights=weights.tolist(),
                    training_mse=mse,
                    development=[],
                )
            for name, circuit in circuits.items():
                arm = report["arms"][name]
                for start, goal, delay in DEV:
                    guard()
                    trace = dict(start=start, goal=goal, cue_delay=delay)
                    arm["development"].append(trace)
                    _closed_loop(start, goal, delay, circuit, motors[name], trace, work)
                arm.update(circuit.receipt(motors[name]))
                arm["summary"] = dict(
                    successes=sum(item["success"] for item in arm["development"]),
                    real_steps=sum(len(item["actions"]) for item in arm["development"]),
                    return_total=sum(item["episode_return"] for item in arm["development"]),
                )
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
