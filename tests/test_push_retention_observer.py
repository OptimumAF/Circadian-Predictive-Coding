"""Push17 retention observations inside the actual private BP probe and return."""

from collections import defaultdict
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
from typing import Any
import weakref

import numpy as np
import pytest

from scripts import push_cube_continuation_study as study
from src.adapters import continuous_probe as probe
from src.adapters import numpy_continuous_bc as bp
from src.core import continuous_bc as core
from src.core.cube_taskspace_state import cube_taskspace_spec
from src.infra import maniskill_push_cube as native
from test_private_continuous_rehearsal import episode, replay, source
from test_push_cube_continuous import FakePushEnvironment


COUNTS: defaultdict[str, int] = defaultdict(int)
PHASES = ("before_probe", "after_probe", "after_return")


def lift(record):
    return replace(
        record,
        spec=cube_taskspace_spec(),
        transitions=tuple(
            replace(
                row,
                observation=(*row.observation, *((0.0,) * 10)),
                next_observation=(*row.next_observation, *((0.0,) * 10)),
            )
            for row in record.transitions
        ),
    )


def owner():
    learner = source()
    policy = replace(learner._policy, spec=cube_taskspace_spec())
    state = learner._state
    learner._policy = policy
    learner._state = replace(
        state,
        policy=policy,
        parameters=(np.pad(state.parameters[0], ((0, 10), (0, 0))), *state.parameters[1:]),
        velocity=(np.pad(state.velocity[0], ((0, 10), (0, 0))), *state.velocity[1:]),
    )
    return learner


def run(learner, observer):
    plan = probe.ContinuousProbePlan(
        lift(episode()), lift(episode("probe_test")), optimizer="full-gauss-newton"
    )
    replay_plan, bank, budget = replay()
    old = lift(bank[0])
    return probe.run_continuous_probe(
        learner,
        plan,
        training_readouts=(old,),
        replay_plan=replay_plan,
        replay_episodes=(old,),
        replay_budget=budget,
        return_training=old,
        endpoint_observer=observer,
    ), budget


@pytest.fixture(scope="module", autouse=True)
def ledger():
    caps = dict(ggn=2, sgd=2, gradient=6, forward=128, solve=2, snapshot=20000)
    sites = (
        (bp.NumpyContinuousBCLearner, "_apply_full_gauss_newton_batch", "ggn"),
        (bp.NumpyContinuousBCLearner, "train_batch", "sgd"),
        (core, "_forward", "forward"),
        (core, "continuous_bc_loss_and_gradients", "gradient"),
        (np.linalg, "lstsq", "solve"),
        (bp, "_snapshot", "snapshot"),
    )

    def metered(original, key):
        def call(*args, **kwargs):
            assert COUNTS[key] < caps[key], f"literal allowance exceeded for {key}"
            COUNTS[key] += 1
            return original(*args, **kwargs)

        return call

    def forbidden(*args, **kwargs):
        pytest.fail("literal retention reached random initialization or an SDK factory")

    with pytest.MonkeyPatch.context() as patch:
        for module, name, key in sites:
            patch.setattr(module, name, metered(getattr(module, name), key))
        patch.setattr(bp.NumpyContinuousBCLearner, "__init__", forbidden)
        patch.setattr(np.random, "default_rng", forbidden)
        patch.setattr(native, "_make_environment", forbidden)
        yield
    if os.environ.get("PUSH_RETENTION_LEDGER"):
        with Path(os.environ["PUSH_RETENTION_LEDGER"]).open("x", encoding="utf8") as output:
            json.dump(dict(COUNTS), output, sort_keys=True)
    assert COUNTS["factories"] <= 7 and COUNTS["control_attempts"] <= 7


@pytest.fixture
def boundary(monkeypatch):
    environments: list[FakePushEnvironment] = []
    borrowed: list[weakref.ReferenceType[bp.NumpyContinuousBCLearner]] = []
    original = study.roll_push

    def factory():
        assert COUNTS["factories"] < 7
        COUNTS["factories"] += 1
        environment = FakePushEnvironment(
            COUNTS,
            horizon=1,
            terminated=len(environments) != 1,
            truncated=len(environments) == 1,
            success=len(environments) != 1,
        )
        environments.append(environment)
        return environment

    def captured(readout, **options):
        borrowed.append(weakref.ref(readout))
        return original(readout, **options)

    monkeypatch.setattr(native, "_make_environment", factory)
    monkeypatch.setattr(study, "roll_push", captured)
    return environments, borrowed


def test_should_record_push_before_after_and_return_without_retaining_readout(boundary):
    environments, borrowed = boundary
    learner = owner()
    before, owners = learner.snapshot_state(), learner._full_source_owners()
    records: dict[str, dict[str, Any]] = {}

    result, budget = run(learner, study.push_retention_observer(records))

    assert result["complete"], result.get("error")
    assert tuple(records) == PHASES
    assert [record["final_success"] for record in records.values()] == [True, False, True]
    assert [record["truncated"] for record in records.values()] == [False, True, False]
    for record in records.values():
        assert record["seed"] == 17 and record["role"] == "train"
        assert record["control_returns"] == record["prediction_returns"] == 1
        assert record["work"]["completed_control_physics_steps"] == 5
        assert not ({"episode", "transitions", "prediction_outputs"} & record.keys())
    assert [env.close_calls for env in environments] == [1, 1, 1]
    assert result["probe"]["progress"]["updates_completed"] == 1
    assert result["return_phase"]["progress"]["updates_completed"] == 1
    assert budget.replay_examples_completed == 2
    learner._require_full_source(before, owners)
    gc.collect()
    assert len(borrowed) == 3 and all(ref() is None for ref in borrowed)


def test_should_keep_paid_return_and_push_control_when_observer_fails(boundary, monkeypatch):
    environments, borrowed = boundary
    factory = native._make_environment
    learner = owner()
    before, owners = learner.snapshot_state(), learner._full_source_owners()
    records: dict[str, dict[str, Any]] = {}

    def fail_last_close():
        env = factory()
        if len(environments) == 3:
            close = env.close

            def interrupted():
                close()
                raise RuntimeError("injected Push close failure")

            monkeypatch.setattr(env, "close", interrupted)
        return env

    monkeypatch.setattr(native, "_make_environment", fail_last_close)
    result, budget = run(learner, study.push_retention_observer(records))

    assert not result["complete"] and result["probe"]["complete"]
    returned = result["return_phase"]
    assert returned["progress"]["updates_completed"] == 1
    assert "Push17 retention rollout incomplete at after_return" in returned["error"]
    assert returned["endpoint_observations"][-1]["completed"] is False
    assert tuple(records) == PHASES
    last = records["after_return"]
    assert not last["complete"] and last["control_returns"] == 1
    assert "injected Push close failure" in last["close_error"]
    assert last["work"]["close_attempts"] == 1 and last["work"]["close_returns"] == 0
    assert budget.replay_examples_completed == 2
    learner._require_full_source(before, owners)
    gc.collect()
    assert len(borrowed) == 3 and all(ref() is None for ref in borrowed)


@pytest.mark.parametrize("fault", ["order", "unknown", "role", "spec", "type"])
def test_should_refuse_invalid_endpoint_before_guard_or_port(boundary, fault):
    environments, borrowed = boundary
    readout = owner()
    phase = "before_probe"
    if fault == "order":
        phase = "after_probe"
    elif fault == "unknown":
        phase = "after_final"
    elif fault == "role":
        readout._policy = replace(readout._policy, training_role="probe_train")
    elif fault == "spec":
        readout = source()
    else:
        readout = object()
    records: dict[str, dict[str, Any]] = {}

    def forbidden(*args):
        pytest.fail("invalid observation reached endpoint guard")

    with pytest.raises(ValueError, match="next fixed endpoint|exact TRAIN TS12"):
        study.push_retention_observer(records)(readout, phase, forbidden)
    assert not environments and not borrowed and not records


def test_should_require_guard_to_execute_the_synchronous_readout(boundary):
    environments, borrowed = boundary
    records: dict[str, dict[str, Any]] = {}
    with pytest.raises(RuntimeError, match="guard did not observe"):
        study.push_retention_observer(records)(owner(), "before_probe", lambda read: None)
    assert not environments and not borrowed and not records
