"""Compose a bounded old-TRAIN return for a disposable learner.

Owns separate prospective return resources and two bounded reports. It never
trains the borrowed checkpoint, exports a child, relabels data or loads files.
"""

from dataclasses import asdict
from copy import deepcopy
import json
from time import monotonic
from typing import Any, Callable

import numpy as np

from src.adapters.continuous_learnability_modes import ContinuousLearner, validate_learner_family
from src.adapters.continuous_probe_rehearsal import _first_order_batch_options
from src.adapters.numpy_continuous_bc import ContinuousBCSnapshot, NumpyContinuousBCLearner
from src.adapters.numpy_continuous_pc import ContinuousPCPolicy, NumpyContinuousPCLearner
from src.adapters.numpy_retained_nearest_bc import (
    NumpyRetainedNearestBCLearner,
    pin_retained_native,
    require_retained_native,
)
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.app.probe_endpoint_observer import _BudgetWitness
from src.app.probe_return_phase import budget_binding, paid_report_guard
from src.core.continuous_demonstration import copy_continuous_episode
from src.core.coupled_circadian_predictive_coding import CoupledCircadianConfig
from src.core.experience import LogicalClock


def _start_warm_family(prior: ContinuousBCSnapshot, family: str) -> ContinuousLearner:
    if family == "bp":
        return NumpyContinuousBCLearner(prior.policy, initial_parameters=prior.parameters)
    circadian = (
        None
        if family == "pc"
        else CoupledCircadianConfig.matched_pc_control()
        if family == "neutral-cpc"
        else CoupledCircadianConfig()
    )
    return NumpyContinuousPCLearner(
        ContinuousPCPolicy(prior.policy, circadian=circadian), initial_parameters=prior.parameters
    )


def run_return_probe(
    source,
    plan,
    training,
    *,
    training_readouts=(),
    check_boundary=None,
    endpoint_observer=None,
    replay_plan=None,
    replay_episodes=(),
    replay_budget=None,
    replay_row_indices=None,
    return_row_weights: tuple[float, ...] | None = None,
    first_order_return=False,
    warm_family: str | None = None,
    current_repeat_indices: tuple[int, ...] | None = None,
):
    # Lazy dependency keeps the default single-stage probe independent of this
    # optional composition; both stages still execute the same qualified loop.
    from src.adapters.continuous_probe import (
        ContinuousProbePlan,
        copy_probe_plan,
        _native_state,
        _require_native_state,
        _RetainedReturnPlan,
        _run_single_probe,
        run_continuous_probe,
        run_retained_nearest_probe,
    )
    from src.adapters.continuous_nearest_probe import owner_identity

    retained = type(source) is NumpyRetainedNearestBCLearner
    acquire: Callable[..., dict[str, Any]]
    options: dict[str, Any]
    if type(first_order_return) is not bool:
        raise ValueError("first-order return flag must be an exact bool")
    if current_repeat_indices is not None and not first_order_return:
        raise ValueError("current repeats require first-order return")
    if warm_family is not None:
        warm_family = validate_learner_family(warm_family)
        if not first_order_return or type(source) is not NumpyContinuousBCLearner:
            raise ValueError("shared warm start requires first-order return from exact TRAIN BP")
    if first_order_return:
        if type(source) not in (NumpyContinuousBCLearner, NumpyContinuousPCLearner):
            raise ValueError("first-order return requires exact BP or PC")
        if (
            type(plan) is not ContinuousProbePlan
            or plan.optimizer != "sgd"
            or plan.diagnostics
            or plan.zero_velocity_control
            or return_row_weights is not None
        ):
            raise ValueError("first-order return requires a plain probe and one old TRAIN packet")
        options = _first_order_batch_options(
            replay_plan, replay_episodes, replay_budget, replay_row_indices, current_repeat_indices
        )
        acquire = _run_single_probe if options else run_continuous_probe
    elif retained:
        if return_row_weights is not None:
            raise ValueError("TRAIN return weights require exact BP")
        if (
            replay_plan is not None
            or replay_budget is not None
            or replay_episodes != ()
            or replay_row_indices is not None
        ):
            raise ValueError("retained-nearest return does not accept BP rehearsal")
        acquire, options = run_retained_nearest_probe, {}
    elif type(source) is NumpyContinuousBCLearner:
        if replay_plan is None or replay_budget is None:
            raise ValueError("BP return requires explicit joint rehearsal")
        acquire, options = (
            run_continuous_probe,
            dict(
                replay_plan=replay_plan,
                replay_episodes=replay_episodes,
                replay_budget=replay_budget,
            ),
        )
        if replay_row_indices is not None:
            options["replay_row_indices"] = replay_row_indices
    else:
        raise ValueError("old TRAIN return requires retained-nearest or rehearsed BP")
    maximum_readouts = 4 if retained else 3
    if type(training_readouts) is not tuple or not 1 <= len(training_readouts) <= maximum_readouts:
        raise ValueError(f"return requires one to {maximum_readouts} declared old TRAIN readouts")
    if check_boundary is not None and not callable(check_boundary):
        raise ValueError("check_boundary must be callable or None")
    readouts = tuple(copy_continuous_episode(item) for item in training_readouts)
    owned = copy_probe_plan(plan, readouts)
    return_plan = _RetainedReturnPlan(
        training,
        owned.evaluation,
        owned.training,
        row_weights=return_row_weights,
        first_order=first_order_return,
    )
    if sum(item == return_plan.training for item in readouts) != 1:
        raise ValueError("return packet must equal exactly one original old TRAIN readout")
    if any(item.role != "train" for item in readouts):
        raise ValueError("old return monitors must retain TRAIN role")

    warm_prior = None
    warm_evidence = None
    if warm_family is not None:
        owners = source._full_source_owners()
        prior = _native_state(source, NumpyContinuousBCLearner)
        source._require_full_source(prior, owners)
        if (
            prior.policy.training_role != "train"
            or prior.completed_updates == 0
            or prior.policy.spec != owned.training.spec
        ):
            raise ValueError("shared warm start requires a learned TRAIN BP with matching spec")
        warm_prior = (source, prior, owners)
        source = _start_warm_family(prior, warm_family)
        warm_evidence = dict(
            family=warm_family,
            prior_updates=prior.completed_updates,
            prior_training_rows=prior.training_examples,
            copied_parameter_bytes=sum(value.nbytes for value in prior.parameters),
            new_initialization_draws=0,
            optimizer_state="fresh_momentum_counters_and_family_wake",
            prior_unchanged=False,
        )

    # Admit both resources now, rather than starting a fresh return clock after
    # the first phase has consumed time. The prior budget is never renewed.
    budget = ToyBudgetSession(ToyExecutionBudget(max_training_updates=1), monotonic)
    clock = LogicalClock()
    binding, limits = budget_binding(budget), budget.budget
    expected_limits = deepcopy(limits)
    unspent = _BudgetWitness(budget, binding, expected_limits, 0)
    scope = (budget, clock, unspent)
    if retained:
        source_pin = pin_retained_native(source)
    elif type(source) is NumpyContinuousPCLearner:
        source_owners = owner_identity(source)
        source_state = _native_state(source, type(source))
    else:
        source_owners = source._full_source_owners()
        source_state = (
            source.snapshot_state()
            if warm_prior is None
            else _native_state(source, NumpyContinuousBCLearner)
        )
        source._require_full_source(source_state, source_owners)
    if warm_prior is not None:
        prior_state = warm_prior[1]
        base = (
            source_state.policy.base
            if isinstance(source, NumpyContinuousPCLearner)
            else source_state.policy
        )
        if (
            base != prior_state.policy
            or source_state.completed_updates != 0
            or source_state.training_examples != 0
            or any(np.count_nonzero(value) for value in source_state.velocity)
            or any(
                not np.array_equal(a, b)
                for a, b in zip(source_state.parameters, prior_state.parameters, strict=True)
            )
        ):
            raise RuntimeError(
                "private warm start differs from the released prior parameters or fresh state"
            )
    inputs = dict(
        plan=asdict(owned), readouts=[asdict(e) for e in readouts], return_plan=asdict(return_plan)
    )
    input_seal = json.dumps(inputs, sort_keys=True, allow_nan=False)
    return_started = False
    returned = None
    return_guard = None
    return_trusted = None
    terminal_witness = None
    terminal_tick = None

    def pure():
        if warm_prior is not None:
            prior_owner, prior_state, prior_owners = warm_prior
            prior_owner._require_full_source(prior_state, prior_owners)
        if (
            budget_binding(budget) != binding
            or budget.budget is not limits
            or asdict(limits) != asdict(expected_limits)
        ):
            raise RuntimeError("original return resource owner changed")
        current = dict(
            plan=asdict(owned),
            readouts=[asdict(e) for e in readouts],
            return_plan=asdict(return_plan),
        )
        if json.dumps(current, sort_keys=True, allow_nan=False) != input_seal:
            raise RuntimeError("original return inputs changed")
        if return_guard is not None:
            try:
                return_guard()
            except Exception:
                returned.clear()
                returned.update(return_trusted)
                raise
        if not return_started:
            unspent.check()
            if type(clock._time) is not int or clock._time != 0:
                raise RuntimeError("return logical clock advanced before return")
        elif terminal_witness is not None:
            terminal_witness.check()
            if type(clock._time) is not int or clock._time != terminal_tick:
                raise RuntimeError("return clock changed after its paid endpoint")

    def boundary():
        if check_boundary is not None:
            check_boundary()
        pure()

    def endpoint(readout, phase, parent_guard):
        nonlocal return_started, returned, return_guard, return_trusted
        if endpoint_observer is not None:
            endpoint_observer(readout, phase, parent_guard)
        parent_guard()
        if phase != "after_probe":
            return
        if return_started:
            raise RuntimeError("return phase already attempted")
        pure()
        return_started = True

        def returned_endpoint(child, stage, guard):
            if stage == "after_probe" and endpoint_observer is not None:
                endpoint_observer(child, "after_return", guard)

        def read_ports():
            nonlocal returned, return_guard, return_trusted, terminal_witness, terminal_tick
            # The supplied source remains frozen. The shared loop creates its
            # own detached candidate/actor/readout for the TRAIN return.
            returned = _run_single_probe(
                readout,
                return_plan,
                training_readouts=readouts,
                check_boundary=lambda: parent_guard(boundary),
                endpoint_observer=returned_endpoint if endpoint_observer is not None else None,
                retained_nearest=retained,
                return_scope=scope,
            )
            return_guard, return_trusted = paid_report_guard(returned)
            count = returned["progress"]["updates_completed"]
            if type(count) is int:
                terminal_witness = _BudgetWitness(budget, binding, expected_limits, count)
                terminal_tick = clock._time

        parent_guard(read_ports)

    original = acquire(
        source,
        owned,
        training_readouts=readouts,
        check_boundary=boundary,
        endpoint_observer=endpoint,
        **options,
    )
    result = dict(
        definition=(
            "continuous_first_order_return_probe_v1"
            if first_order_return
            else "continuous_retained_return_probe_v1"
            if retained
            else "continuous_bp_return_probe_v1"
        ),
        complete=False,
        error=None,
        probe=original,
        return_phase=returned,
        classification="isolated original old TRAIN return; native recovery unmeasured",
    )
    if warm_evidence is not None:
        result["warm_start"] = warm_evidence
    original_guard, original_trusted = paid_report_guard(original)
    try:
        # No opaque callbacks after the existing loop's final owner/clock check.
        # Close from native fields and the already admitted report/resource owners.
        pure()
        if warm_evidence is not None:
            warm_evidence["prior_unchanged"] = True
        if retained:
            require_retained_native(source, source_pin, observe=False)
        elif type(source) is NumpyContinuousPCLearner:
            _require_native_state(source, type(source), source_state)
            if any(a is not b for a, b in zip(owner_identity(source), source_owners, strict=True)):
                raise RuntimeError("first-order return source owner replaced")
        else:
            source._require_full_source(source_state, source_owners)
        original_guard()
        if (
            original.get("complete") is not True
            or returned is None
            or returned.get("complete") is not True
        ):
            raise RuntimeError("private acquisition or old TRAIN return incomplete")
        if terminal_witness is None:
            raise RuntimeError("return resource proof missing")
        terminal_witness.check()
        if type(clock._time) is not int or clock._time != 1:
            raise RuntimeError("return logical-clock observation changed")
        before_return = returned["checkpoints"][0]["scores"]
        after_new = original["checkpoints"][-1]["scores"]
        if json.dumps(before_return, sort_keys=True, allow_nan=False) != json.dumps(
            after_new, sort_keys=True, allow_nan=False
        ):
            raise RuntimeError("return zero checkpoint differs from paid private endpoint")
        result["complete"] = True
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        try:
            original_guard()
        except Exception:
            original.clear()
            original.update(original_trusted)
    result["work"] = dict(
        training_attempts=sum(
            r["work"]["training_attempts"] for r in (original, returned) if r is not None
        ),
        training_rows_attempted=sum(
            r["work"]["training_rows_attempted"] for r in (original, returned) if r is not None
        ),
        scope="private and old-TRAIN return attempts; source preparation and diagnostics additional",
    )
    return result
