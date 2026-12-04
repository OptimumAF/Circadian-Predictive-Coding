"""Reuse a context-local actuator predictor after a TRAIN transition arrives."""

from dataclasses import asdict
from time import perf_counter
from typing import Any

from src.adapters.line_actuator_adaptation import ACTIONS, TransitionTarget, _target
from src.adapters.line_actuator_cpc import (
    FAMILIES,
    NativeActuatorResidual,
    make_native_models,
    verify_matched_native_states,
)
from src.adapters.line_hidden_actuator import (
    ARRIVALS,
    FIXED_FEATURE,
    HIDDEN_PHASES,
    RSS_BYTES,
    WALL_SECONDS,
    _point,
    _success_latency,
    describe as describe_hidden,
)
from src.adapters.numpy_continuous_pc import ContinuousPCSnapshot
from src.core.coupled_energy import Array
from src.core.experience import LogicalClock
from src.core.learner_ports import TrainingUpdateFailed
from src.shared.process_memory import ProcessRssSampler

CONTEXTS = ("positive", "negative")


def describe() -> dict[str, Any]:
    protocol = describe_hidden()
    protocol.update(
        protocol_id="line_actuator_arrived_context_reuse_v1",
        methods=FAMILIES,
        owner_slots=CONTEXTS,
        initial_route="positive",
        route_feedback="signed physical gain from arrived TRAIN transition only",
        reused_controls="line_actuator_hidden_context_native_v1",
    )
    return protocol


def _route(gain: float) -> str:
    if type(gain) is not float or gain not in (-1.0, 1.0):
        raise ValueError("observed actuator gain must be a known signed transition")
    return "positive" if gain > 0 else "negative"


def _read_owners(models: dict[str, NativeActuatorResidual], work: dict[str, int]):
    states = {}
    for name, model in models.items():
        work["explicit_snapshot_attempts"] += 1
        states[name] = model.read_state()
        work["explicit_snapshot_returned"] += 1
    return states


def _storage(model: NativeActuatorResidual, work: dict[str, int]) -> int:
    work["explicit_snapshot_attempts"] += 1
    state = model.learner.snapshot_state()
    work["explicit_snapshot_returned"] += 1
    arrays: tuple[Array, ...] = (*state.parameters, *state.velocity)
    if isinstance(state, ContinuousPCSnapshot) and state.wake_state is not None:
        arrays = (*arrays, state.wake_state.chemical_state, state.wake_state.plasticity_state)
    return sum(array.nbytes for array in arrays)


def _readout(
    banks: dict[str, dict[str, NativeActuatorResidual]],
    route: str,
    physical_phase: int,
    phase: dict[str, Any],
    count: int,
    clock: LogicalClock,
    work: dict[str, int],
) -> None:
    models = banks[route]
    before = _read_owners(models, work)
    _point(models, {}, physical_phase, phase, count, clock, work)
    phase["points"][-1]["route"] = route
    if _read_owners(models, work) != before:
        raise ValueError("development readout changed a routed actuator owner")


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
            "route_assignments",
            "route_changes",
            "explicit_snapshot_attempts",
            "explicit_snapshot_returned",
            "inactive_checks",
        ),
        0,
    )
    counters = {
        name: {
            route: dict(updates_attempted=0, updates_returned=0, rows_returned=0)
            for route in CONTEXTS
        }
        for name in FAMILIES
    }
    report: dict[str, Any] = dict(
        protocol=describe(),
        status="incomplete",
        reason=None,
        work=work,
        native_arms=counters,
        phases=[],
        storage=None,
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
                    raise ValueError("routed actuator resource budget exhausted")

            guard()
            banks = {route: make_native_models() for route in CONTEXTS}
            initial = {route: _read_owners(models, work) for route, models in banks.items()}
            verify_matched_native_states(initial["positive"], 0)
            verify_matched_native_states(initial["negative"], 0)
            if initial["positive"] != initial["negative"]:
                raise ValueError("routed actuator banks did not start from the same native state")
            report["storage"] = {
                name: {route: _storage(banks[route][name], work) for route in CONTEXTS}
                for name in FAMILIES
            }
            route = "positive"
            assigned = dict.fromkeys(CONTEXTS, 0)
            clock = LogicalClock()
            for index, physical_phase in enumerate(HIDDEN_PHASES):
                phase: dict[str, Any] = dict(
                    index=index, physical_phase=physical_phase, points=[], train=[]
                )
                report["phases"].append(phase)
                _readout(banks, route, physical_phase, phase, 0, clock, work)
                for step in range(ARRIVALS):
                    guard()
                    tick = clock.now()
                    action = ACTIONS[step % len(ACTIONS)]
                    row: dict[str, Any] = dict(
                        feature_tick=tick, action=action, route_before=route, updates={}
                    )
                    phase["train"].append(row)
                    observed = _target(tick, physical_phase, action, work, "train")
                    clock.advance_to(tick + 1)
                    routed = _route(observed.signed_effect)
                    work["route_assignments"] += 1
                    work["route_changes"] += int(routed != route)
                    route = routed
                    row.update(
                        label_tick=clock.now(),
                        observed_gain=observed.signed_effect,
                        route_after=route,
                    )
                    inactive = banks["negative" if route == "positive" else "positive"]
                    frozen = _read_owners(inactive, work)
                    arrived = TransitionTarget(tick, FIXED_FEATURE, observed.signed_effect)
                    for name, model in banks[route].items():
                        counter = counters[name][route]
                        receipt: dict[str, Any] = dict(returned=False)
                        row["updates"][name] = receipt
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
                        counter["rows_returned"] += 2
                    assigned[route] += 1
                    if _read_owners(inactive, work) != frozen:
                        raise ValueError("inactive actuator owner changed after unrelated TRAIN")
                    row["inactive_owners_unchanged"] = True
                    work["inactive_checks"] += 1
                    _readout(banks, route, physical_phase, phase, step + 1, clock, work)
                phase["native_states"] = {
                    name: _read_owners(models, work) for name, models in banks.items()
                }
                for name, states in phase["native_states"].items():
                    verify_matched_native_states(states, assigned[name])
                phase["summary"] = {name: _success_latency(phase, name) for name in FAMILIES}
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
