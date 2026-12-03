"""First-order probe/return through the real frozen rollout with fake scenes."""

from dataclasses import asdict
import gc
from typing import Any
import weakref

import numpy as np
import pytest

from scripts import maniskill_continuous_smoke as smoke
from src.adapters import continuous_probe as probe
from src.adapters import numpy_continuous_bc as bp
from src.adapters import numpy_continuous_pc as pc
from src.core.continuous_demonstration import (
    ContinuousEpisode,
    ContinuousTransition,
    continuous_training_pairs,
)
from src.core.coupled_circadian_predictive_coding import CoupledCircadianConfig
from src.core.cube_taskspace_state import cube_taskspace_spec
from src.core.pick_cube_probe_context import pick_cube_probe_binding
from src.core.pick_cube_taskspace_history import PickCubeTaskSpaceHistoryRecipe
from src.infra import maniskill_continuous as native
from test_continuous_probe import FAMILIES, assert_state
from test_state_quaternion_robot_learning import QuaternionEnvironment

PHASES = ("before_probe", "after_probe", "after_return")
READOUTS = (("train", 17), ("probe_train", 23), ("probe_test", 24))


class CloseFailureEnvironment(QuaternionEnvironment):
    def close(self):
        super().close()
        # A stored exception would keep the rollout stack alive in the fixture.
        raise RuntimeError("literal final close failure")


def literal_episode(role):
    if role == "train":
        episode_id, context, command = "pick-cube-readiness-teacher-17", "pick-cube", 0.1
    else:
        binding = pick_cube_probe_binding(role)
        episode_id, context = binding.episode_id, binding.context
        command = 0.25 if role == "probe_train" else -0.25
    action = (command, 0.0, 0.0, -1.0)
    prefix = (0.0, 0.25, 0.0, 0.0, 0.5, 0.0, 0.0)
    frames = (prefix + (0.0,) * 5, prefix + action + (1 / 6,), prefix + action + (2 / 6,))
    return ContinuousEpisode(
        episode_id,
        context,
        role,
        cube_taskspace_spec(),
        (
            ContinuousTransition(0, frames[0], action, 0.0, frames[1], False, False),
            ContinuousTransition(1, frames[1], action, 0.0, frames[2], True, False),
        ),
    )


def source(family):
    base = bp.ContinuousBCPolicy(cube_taskspace_spec(), hidden_dim=2, seed=17)
    if family == "bp":
        return bp.NumpyContinuousBCLearner(base)
    chemistry = (
        None
        if family == "pc"
        else CoupledCircadianConfig.matched_pc_control()
        if family == "neutral-cpc"
        else CoupledCircadianConfig()
    )
    return pc.NumpyContinuousPCLearner(pc.ContinuousPCPolicy(base, circadian=chemistry))


@pytest.mark.parametrize(
    "family,fail_close", [*((family, False) for family in FAMILIES), ("active-cpc", True)]
)
def test_should_score_fixed_frozen_resets_through_private_return(
    monkeypatch, tmp_path, family, fail_close
):
    old, fresh, heldout = (literal_episode(role) for role, _ in READOUTS)
    value = probe.ContinuousProbePlan(fresh, heldout)
    original_inputs = (asdict(value), asdict(old))
    owner = source(family)
    port = "train_batch" if family == "bp" else "train_batch_with_work"
    train = getattr(type(owner), port)
    old_pairs = continuous_training_pairs(old, role="train")
    fresh_pairs = continuous_training_pairs(fresh, role="probe_train")
    expected_updates = (old_pairs, fresh_pairs, old_pairs)
    paid_rows: list[int] = []

    def update(learner, features, targets):
        i = len(paid_rows)
        assert i < len(expected_updates) and (learner is owner) == (i == 0)
        expected_features, expected_targets = expected_updates[i]
        np.testing.assert_array_equal(features, expected_features)
        np.testing.assert_array_equal(targets, expected_targets)
        paid_rows.append(len(features))
        return train(learner, features, targets)

    def forbidden(*args, **kwargs):
        pytest.fail("fixture admitted a solver, teacher or additional model RNG")

    monkeypatch.setattr(type(owner), port, update)
    monkeypatch.setattr(np.linalg, "lstsq", forbidden)
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    monkeypatch.setattr(smoke, "PickCubeCorrectionQuery", forbidden)
    update(owner, *map(np.asarray, old_pairs))
    before = owner.snapshot_state()
    original_native_state = owner._state
    environments: list[QuaternionEnvironment] = []
    results: list[dict[str, Any]] = []
    phases: list[str] = []
    borrowed: list[weakref.ReferenceType] = []

    def factory():
        assert len(environments) < 9
        environment = (
            CloseFailureEnvironment()
            if fail_close and len(environments) == 8
            else QuaternionEnvironment()
        )
        environment.bad_reward = np.array([0.0])
        environments.append(environment)
        return environment

    monkeypatch.setattr(native, "_make_environment", factory)
    monkeypatch.setattr(smoke, "version", lambda _: "literal-return")

    def observe(readout, phase, guard):
        assert phase == PHASES[len(phases)] and readout is not owner
        phases.append(phase)
        borrowed.append(weakref.ref(readout))
        snapshot = readout.snapshot_state()
        updates = len(phases)
        assert (snapshot.completed_updates, snapshot.training_examples) == (updates, 2 * updates)

        for role, seed in READOUTS:
            options: dict[str, Any] = {"train_seed" if role == "train" else f"{role}_seed": seed}
            output = tmp_path / f"{phase}-{role}-{seed}.json"

            def score():
                outcome = smoke.run_frozen_rollout(
                    output,
                    learner=readout,
                    action_history_recipe=PickCubeTaskSpaceHistoryRecipe(),
                    **options,
                )
                assert outcome.corrections is None and output.stat().st_size <= 128 * 1024
                report = outcome.report
                results.append(report)
                if not report["complete"]:
                    raise RuntimeError(f"frozen readout incomplete at {phase}/{role}")

            guard(score)
        assert_state(snapshot, readout.snapshot_state())

    result = probe.run_continuous_probe(
        owner,
        value,
        first_order_return=True,
        return_training=old,
        training_readouts=(old,),
        endpoint_observer=observe,
    )
    assert result["complete"] is not fail_close, result.get("error")
    assert tuple(phases) == PHASES and paid_rows == [2, 2, 2]
    assert len(environments) == len(results) == 9
    assert [env.reset_calls for env in environments] == [[17], [23], [24]] * 3
    assert all(env.close_calls == 1 and len(env.commands) == 2 for env in environments)
    for report, (role, seed) in zip(results, READOUTS * 3, strict=True):
        assert (report["role"], report["seed"]) == (role, seed)
        assert report["prediction_attempts"] == report["prediction_returns"] == 2
        assert report["optimizer_updates"] == 0
        if report["complete"]:
            assert report["episode"]["role"] == role
            assert report["original_owner_exact"] is report["frozen_state_exact"] is True
            assert report["sparse_return"] == 0
            if role != "train":
                assert report["scoring_only"] is True
    assert result["probe"]["complete"] is True
    returned = result["return_phase"]
    assert returned["endpoint_observations"][-1]["completed"] is not fail_close
    assert result["probe"]["applied_updates"][0]["episode_id"] == fresh.episode_id
    assert returned["applied_updates"][0]["episode_id"] == old.episode_id
    for stage in (result["probe"], returned):
        assert stage["progress"] == dict(
            updates_completed=1, replay_examples_completed=0, next_tick=2
        )
        assert stage["work"]["training_rows_completed"] == 2
    if fail_close:
        assert "frozen readout incomplete at after_return/probe_test" in returned["error"]
        assert "literal final close failure" in str(results[-1])
        assert sum(not report["complete"] for report in results) == 1
    assert_state(before, owner.snapshot_state())
    assert owner._state is original_native_state
    assert (asdict(value), asdict(old)) == original_inputs
    gc.collect()
    assert len(borrowed) == 3 and all(reference() is None for reference in borrowed)
