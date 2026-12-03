"""Shared mixed policy initialization through the disposable two-stage probe."""

from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest

from src.adapters import continuous_nearest_return as returning
from src.adapters import continuous_probe as probe
from src.adapters import numpy_continuous_bc as bp
from src.adapters import numpy_continuous_pc as pc
from src.core.continuous_bc import MIXED_OBJECTIVE, Parameters
from src.core.continuous_demonstration import continuous_training_pairs
from src.core.continuous_pc import CONTINUOUS_PC_MIXED_ENERGY_ID
from test_continuous_probe import FAMILIES, assert_state
from test_continuous_return_frozen_rollout import literal_episode


def forbidden(*args, **kwargs):
    pytest.fail("shared warm probe admitted a random initializer, solver or invalid request")


@pytest.fixture
def warm_inputs(monkeypatch):
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    monkeypatch.setattr(np.linalg, "lstsq", forbidden)
    old, fresh, heldout = (literal_episode(role) for role in ("train", "probe_train", "probe_test"))
    policy = bp.ContinuousBCPolicy(old.spec, hidden_dim=2, binary_gripper_axis=3)
    parameters = (
        np.arange(24, dtype=np.float64).reshape(12, 2) / 30 - 0.4,
        np.array([0.1, -0.2]),
        np.arange(8, dtype=np.float64).reshape(2, 4) / 20 - 0.2,
        np.array([-0.2, 0.1, 0.3, -0.5]),
    )
    owner = bp.NumpyContinuousBCLearner(policy, initial_parameters=parameters)
    initial = owner.snapshot_state()
    parameters[0][:] = 0
    assert_state(initial, owner.snapshot_state())
    velocity = cast(Parameters, tuple(np.full_like(value, 0.1) for value in initial.velocity))
    prior = replace(initial, completed_updates=7, training_examples=23, velocity=velocity)
    owner.restore_state(prior)
    return owner, prior, old, probe.ContinuousProbePlan(fresh, heldout)


@pytest.mark.parametrize("family", FAMILIES)
def test_should_adapt_from_identical_frozen_parameters_with_fresh_local_state(
    monkeypatch, warm_inputs, family
):
    owner, prior, old, plan = warm_inputs
    state_identity = owner._state
    snapshot = owner.snapshot_state
    features = np.asarray([row.observation for row in old.transitions])
    baseline = owner.predict(features)
    monkeypatch.setattr(owner, "snapshot_state", forbidden)
    old_pairs = continuous_training_pairs(old, role="train")
    fresh_pairs = continuous_training_pairs(plan.training, role="probe_train")
    kind = bp.NumpyContinuousBCLearner if family == "bp" else pc.NumpyContinuousPCLearner
    method = "train_batch" if family == "bp" else "train_batch_with_work"
    native = getattr(kind, method)
    packets: list[int] = []
    observed = []

    def train(child, x, y):
        assert child is not owner and len(packets) < 2
        expected_x, expected_y = (fresh_pairs, old_pairs)[len(packets)]
        np.testing.assert_array_equal(x, expected_x)
        np.testing.assert_array_equal(y, expected_y)
        packets.append(len(x))
        return native(child, x, y)

    def observe(readout, phase, guard):
        guard()
        state = readout.snapshot_state()
        observed.append((phase, state.completed_updates, state.training_examples))
        assert type(readout) is kind and readout is not owner
        assert owner._state is state_identity
        assert_state(prior, snapshot())
        if family in ("active-cpc", "neutral-cpc"):
            assert state.wake_state.wake_updates == state.completed_updates
        elif family == "pc":
            assert state.wake_state is None
        if phase == "before_probe":
            np.testing.assert_array_equal(readout.predict(features), baseline)
            for imported, original, velocity in zip(
                state.parameters, prior.parameters, state.velocity, strict=True
            ):
                np.testing.assert_array_equal(imported, original)
                np.testing.assert_array_equal(velocity, np.zeros_like(original))
            if family in ("active-cpc", "neutral-cpc"):
                np.testing.assert_array_equal(state.wake_state.chemical_state, np.zeros(2))
                np.testing.assert_array_equal(state.wake_state.plasticity_state, np.ones(2))

    monkeypatch.setattr(kind, method, train)
    report = probe.run_continuous_probe(
        owner,
        plan,
        warm_family=family,
        first_order_return=True,
        return_training=old,
        training_readouts=(old,),
        endpoint_observer=observe,
    )
    assert report["complete"], report["error"]
    assert report["warm_start"] == dict(
        family=family,
        prior_updates=7,
        prior_training_rows=23,
        copied_parameter_bytes=304,
        new_initialization_draws=0,
        optimizer_state="fresh_momentum_counters_and_family_wake",
        prior_unchanged=True,
    )
    assert observed == [("before_probe", 0, 0), ("after_probe", 1, 2), ("after_return", 2, 4)]
    assert packets == [2, 2] and report["work"]["training_rows_attempted"] == 4
    objective = MIXED_OBJECTIVE if family == "bp" else CONTINUOUS_PC_MIXED_ENERGY_ID
    for stage, source_updates in (("probe", 0), ("return_phase", 1)):
        result = report[stage]
        assert result["source_updates"] == source_updates
        assert result["source_training_examples"] == 2 * source_updates
        assert result["progress"] == dict(
            updates_completed=1, replay_examples_completed=0, next_tick=2
        )
        assert result["applied_updates"][0]["diagnostic"]["definition"] == objective
        assert result["applied_updates"][0]["applied_at"] == 1
    assert owner._state is state_identity
    assert_state(prior, snapshot())


@pytest.mark.parametrize(
    "fault", ["flag", "family", "pc_source", "untrained", "probe_source", "final"]
)
def test_should_refuse_ineligible_warm_requests_before_private_initialization(
    monkeypatch, warm_inputs, fault
):
    owner, prior, old, plan = warm_inputs
    monkeypatch.setattr(returning, "_start_warm_family", forbidden)
    source: Any = owner
    options: dict[str, Any] = dict(
        warm_family="pc", first_order_return=True, return_training=old, training_readouts=(old,)
    )
    if fault == "flag":
        options["first_order_return"] = False
    elif fault == "family":
        options["warm_family"] = True
    elif fault == "pc_source":
        source = pc.NumpyContinuousPCLearner(
            pc.ContinuousPCPolicy(prior.policy), initial_parameters=prior.parameters
        )
    elif fault in ("untrained", "probe_source"):
        policy = (
            replace(prior.policy, training_role="probe_train")
            if fault == "probe_source"
            else prior.policy
        )
        source = bp.NumpyContinuousBCLearner(policy, initial_parameters=prior.parameters)
        if fault == "probe_source":
            source.restore_state(replace(prior, policy=policy))
    else:
        options["return_training"] = replace(old, role="final_test")
    with pytest.raises(ValueError, match="warm start|learner_family|TRAIN"):
        probe.run_continuous_probe(source, plan, **options)
    assert_state(prior, owner.snapshot_state())


def test_should_preserve_paid_probe_and_refuse_return_when_prior_owner_is_replaced(warm_inputs):
    owner, prior, old, plan = warm_inputs

    def observe(readout, phase, guard):
        if phase == "after_probe":
            owner.restore_state(prior)

    result = probe.run_continuous_probe(
        owner,
        plan,
        warm_family="active-cpc",
        first_order_return=True,
        return_training=old,
        training_readouts=(old,),
        endpoint_observer=observe,
    )
    assert not result["complete"] and not result["warm_start"]["prior_unchanged"]
    assert result["return_phase"] is None
    assert result["probe"]["progress"]["updates_completed"] == 1
    assert len(result["probe"]["applied_updates"]) == 1
    assert "owner replaced" in result["probe"]["error"]
    assert_state(prior, owner.snapshot_state())


def test_should_refuse_changed_warm_parameters_before_any_probe(monkeypatch, warm_inputs):
    owner, prior, old, plan = warm_inputs
    start = returning._start_warm_family

    def changed(*args):
        child = start(*args)
        child._state.parameters[0][0, 0] += 1.0
        return child

    monkeypatch.setattr(returning, "_start_warm_family", changed)
    monkeypatch.setattr(probe, "_run_single_probe", forbidden)
    with pytest.raises(RuntimeError, match="private warm start differs"):
        probe.run_continuous_probe(
            owner,
            plan,
            warm_family="neutral-cpc",
            first_order_return=True,
            return_training=old,
            training_readouts=(old,),
        )
    assert_state(prior, owner.snapshot_state())
