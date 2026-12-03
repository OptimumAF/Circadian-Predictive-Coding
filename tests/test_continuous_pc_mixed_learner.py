"""Owned mixed PC/CPC updates and the existing isolated/frozen entry points."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from scripts import maniskill_continuous_smoke as smoke
from src.adapters import continuous_probe as probe
from src.adapters import numpy_continuous_bc as bp
from src.adapters import numpy_continuous_pc as pc
from src.core import continuous_pc as energy
from src.core.continuous_cpc import advance_continuous_wake, gate_continuous_gradients
from src.core.continuous_pc_inference import infer_continuous_pc
from src.core.coupled_circadian_predictive_coding import CoupledCircadianConfig
from src.core.learner_ports import TrainingUpdateFailed
from src.core.pick_cube_taskspace_history import PickCubeTaskSpaceHistoryRecipe
from src.infra import maniskill_continuous as native
from test_continuous_cpc import assert_full, coupled
from test_continuous_pc_mixed_gripper import problem
from test_continuous_return_frozen_rollout import literal_episode
from test_state_quaternion_robot_learning import QuaternionEnvironment


def mixed_policy(spec, family="pc"):
    chemistry = (
        None
        if family == "pc"
        else CoupledCircadianConfig.matched_pc_control()
        if family == "neutral-cpc"
        else CoupledCircadianConfig()
    )
    return pc.ContinuousPCPolicy(
        bp.ContinuousBCPolicy(spec, hidden_dim=2, seed=17, binary_gripper_axis=3),
        inference_steps=2,
        circadian=chemistry,
    )


@pytest.mark.parametrize("family", ["pc", "neutral-cpc", "active-cpc"])
def test_should_publish_exact_mixed_native_update_with_the_existing_wake_rule(family):
    _, x, y, _, spec = problem()
    policy = mixed_policy(spec, family)
    owner = pc.NumpyContinuousPCLearner(policy)
    reference = bp.NumpyContinuousBCLearner(policy.base)
    before = owner.snapshot_state()
    np.testing.assert_array_equal(owner.predict(x), reference.predict(x))
    expected = infer_continuous_pc(
        coupled(before.parameters),
        x,
        y,
        (policy.precision,),
        spec,
        max_steps=policy.inference_steps,
        learning_rate=policy.inference_learning_rate,
        policy=policy.inference_policy,
        binary_gripper_axis=3,
    )
    gradients = expected.evaluation.parameter_gradients
    wake = before.wake_state
    if policy.circadian is not None:
        assert wake is not None
        wake = advance_continuous_wake(wake, expected.latents, policy.circadian)
        gradients = gate_continuous_gradients(gradients, wake.plasticity_state)
    flattened = (
        gradients.hidden_weights[0],
        gradients.hidden_biases[0][0],
        gradients.output_weight,
        gradients.output_bias[0],
    )
    result = owner.train_batch_with_work(x, y)
    after = owner.snapshot_state()
    assert result.diagnostic.definition == energy.CONTINUOUS_PC_MIXED_ENERGY_ID
    assert result.diagnostic.value == expected.evaluation.energy
    assert result.task_loss == expected.evaluation.task_loss
    assert result.inference == expected.diagnostics and result.work["published_updates"] == 1
    assert (after.completed_updates, after.training_examples) == (1, 2)
    for actual, initial, velocity, gradient in zip(
        after.parameters, before.parameters, after.velocity, flattened, strict=True
    ):
        np.testing.assert_array_equal(velocity, gradient)
        np.testing.assert_array_equal(actual, initial - policy.base.learning_rate * velocity)
    assert_full(after, replace(after, wake_state=wake))
    child = owner.fork()
    assert_full(after, child.snapshot_state())
    assert asdict(child.policy) == asdict(policy)


@pytest.mark.parametrize("fault", ["label", "role", "objective", "post_proposal"])
def test_should_preserve_mixed_owner_and_wake_on_admission_or_late_failure(monkeypatch, fault):
    _, x, y, _, spec = problem()
    owner = pc.NumpyContinuousPCLearner(mixed_policy(spec, "active-cpc"))
    before, original = owner.snapshot_state(), owner._state

    def forbidden(*args, **kwargs):
        pytest.fail("invalid mixed input reached latent inference")

    if fault in ("label", "role"):
        monkeypatch.setattr(pc, "_infer_update", forbidden)
        if fault == "label":
            y[0, 3] = 0.0
            with pytest.raises(ValueError, match="exact endpoint labels"):
                owner.train_batch_with_work(x, y)
        else:
            with pytest.raises(ValueError, match="role"):
                owner.train_episode(literal_episode("probe_test"))
    else:
        if fault == "objective":
            evaluate = energy.evaluate_continuous_pc_mixed

            def mislabeled(*args, **kwargs):
                return replace(
                    evaluate(*args, **kwargs), energy_definition=energy.CONTINUOUS_PC_ENERGY_ID
                )

            monkeypatch.setattr(energy, "evaluate_continuous_pc_mixed", mislabeled)
        else:

            def failed_predict(*args, **kwargs):
                raise FloatingPointError("literal candidate prediction failure")

            monkeypatch.setattr(energy, "predict_continuous_pc", failed_predict)
        with pytest.raises(TrainingUpdateFailed) as caught:
            owner.train_batch_with_work(x, y)
        work = caught.value.work
        assert caught.value.definition == energy.CONTINUOUS_PC_MIXED_ENERGY_ID
        assert work["inference_returns"] == 1 and work["published_updates"] == 0
        assert (
            work["chemistry_returns"]
            == work["parameter_proposals_completed"]
            == int(fault == "post_proposal")
        )
    assert owner._state is original
    assert_full(before, owner.snapshot_state())


def test_should_keep_mixed_diagnostic_in_both_paid_private_receipts():
    old, fresh, heldout = (literal_episode(role) for role in ("train", "probe_train", "probe_test"))
    owner = pc.NumpyContinuousPCLearner(mixed_policy(old.spec, "active-cpc"))
    before = owner.snapshot_state()
    result = probe.run_continuous_probe(
        owner,
        probe.ContinuousProbePlan(fresh, heldout),
        training_readouts=(old,),
        return_training=old,
        first_order_return=True,
    )
    assert result["complete"], result["error"]
    for stage, expected_episode in ((result["probe"], fresh), (result["return_phase"], old)):
        receipt = stage["applied_updates"][0]
        assert receipt["episode_id"] == expected_episode.episode_id
        assert receipt["diagnostic"]["definition"] == energy.CONTINUOUS_PC_MIXED_ENERGY_ID
        assert receipt["diagnostic"] == stage["native_updates"][0]["diagnostic"]
        assert stage["progress"] == dict(
            updates_completed=1, replay_examples_completed=0, next_tick=2
        )
    assert_full(before, owner.snapshot_state())


def test_should_report_mixed_source_objective_in_the_existing_frozen_rollout(monkeypatch, tmp_path):
    old = literal_episode("train")
    owner = pc.NumpyContinuousPCLearner(mixed_policy(old.spec, "neutral-cpc"))
    owner.train_episode(old)
    before = owner.snapshot_state()
    environment = QuaternionEnvironment()
    environment.bad_reward = np.array([0.0])
    monkeypatch.setattr(native, "_make_environment", lambda: environment)
    monkeypatch.setattr(smoke, "version", lambda _: "literal-mixed-learner")
    result = smoke.run_frozen_rollout(
        tmp_path / "mixed.json",
        learner=owner,
        action_history_recipe=PickCubeTaskSpaceHistoryRecipe(),
    ).report
    assert result["complete"], result
    assert result["source_update_definition"] == energy.CONTINUOUS_PC_MIXED_ENERGY_ID
    assert result["source_wake_updates"] == 1 and result["optimizer_updates"] == 0
    assert result["prediction_returns"] == len(environment.commands) == 2
    assert environment.reset_calls == [17] and environment.close_calls == 1
    assert_full(before, owner.snapshot_state())
