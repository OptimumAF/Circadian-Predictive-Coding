"""Match the existing BC task likelihood without changing PC inference semantics."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from src.core import continuous_bc as bc
from src.core import continuous_pc as pc
from src.core.continuous_demonstration import ContinuousActionSpec
from src.core.continuous_pc_inference import infer_continuous_pc
from src.core.coupled_energy import CoupledParameters
from src.core.coupled_inference import CoupledInferencePolicy
from test_continuous_pc import difference, parameter_arrays


def problem(gripper_bias=0.3):
    parameters = CoupledParameters(
        (np.array([[0.2, -0.1], [-0.3, 0.4]]),),
        (np.array([[0.05, 0.2]]),),
        np.array([[0.1, -0.3, 0.2, 0.6], [-0.2, 0.4, 0.3, -0.1]]),
        np.array([[0.2, -0.1, 0.05, gripper_bias]]),
    )
    spec = ContinuousActionSpec(2, ("m", "m", "m", "normalized_gripper"), (-1.0,) * 4, (1.0,) * 4)
    features = np.array([[0.4, -0.2], [0.1, 0.5]])
    targets = np.array([[0.1, -0.3, 0.2, 1.0], [-0.2, 0.4, -0.5, 1.0]])
    return parameters, features, targets, (0.7,), spec


@pytest.mark.parametrize("gripper_bias", [0.3, -100.0])
def test_should_match_bc_loss_and_output_partial_at_the_same_feedforward_state(gripper_bias):
    params, x, y, beta, spec = problem(gripper_bias)
    latents = pc.feedforward_continuous_latents(params, x, spec)
    result = pc.evaluate_continuous_pc_mixed(
        params, x, y, latents, beta, spec, binary_gripper_axis=3
    )
    reference = bc.continuous_bc_loss_and_gradients(
        x,
        y,
        (
            params.hidden_weights[0],
            params.hidden_biases[0][0],
            params.output_weight,
            params.output_bias[0],
        ),
        spec,
        binary_gripper_axis=3,
    )
    assert result.energy_definition == pc.CONTINUOUS_PC_MIXED_ENERGY_ID
    assert result.task_definition == bc.MIXED_OBJECTIVE and result.hidden_penalties == (0.0,)
    assert result.energy == result.task_loss == reference.loss
    np.testing.assert_array_equal(result.predictions, reference.predictions)
    np.testing.assert_array_equal(result.parameter_gradients.output_weight, reference.gradients[2])
    np.testing.assert_array_equal(result.parameter_gradients.output_bias[0], reference.gradients[3])
    if gripper_bias == -100.0:
        np.testing.assert_array_equal(result.predictions[:, 3], [-1.0, -1.0])
        assert result.parameter_gradients.output_bias[0, 3] == -0.5


def test_should_match_every_free_latent_and_parameter_partial_by_central_difference():
    params, x, y, beta, spec = problem()
    latents = (np.array([[0.25, -0.3], [0.1, 0.2]]),)

    def evaluate():
        return pc.evaluate_continuous_pc_mixed(
            params, x, y, latents, beta, spec, binary_gripper_axis=3
        )

    result = evaluate()
    inputs = (*parameter_arrays(params), *latents)
    gradients = (*parameter_arrays(result.parameter_gradients), *result.latent_gradients)
    for array, gradient in zip(inputs, gradients, strict=True):
        np.testing.assert_allclose(
            gradient, difference(array, lambda: evaluate().energy), atol=2e-9, rtol=2e-7
        )


def test_should_use_mixed_energy_through_every_bounded_inference_step(monkeypatch):
    params, x, y, beta, spec = problem()
    initial = pc.feedforward_continuous_latents(params, x, spec)
    evaluate = pc.evaluate_continuous_pc_mixed
    energies: list[float] = []

    def record(*args, **options):
        assert options == {"binary_gripper_axis": 3}
        result = evaluate(*args, **options)
        energies.append(result.energy)
        return result

    def forbidden(*args, **kwargs):
        pytest.fail("mixed inference used the default MSE energy")

    monkeypatch.setattr(pc, "evaluate_continuous_pc_mixed", record)
    monkeypatch.setattr(pc, "evaluate_continuous_pc", forbidden)
    result = infer_continuous_pc(
        params,
        x,
        y,
        beta,
        spec,
        max_steps=2,
        learning_rate=0.05,
        policy=CoupledInferencePolicy(),
        binary_gripper_axis=3,
    )
    assert result.diagnostics.accepted_steps == 2 and len(energies) == 3
    assert energies[0] > energies[1] > energies[2] == result.evaluation.energy
    assert result.evaluation.task_definition == bc.MIXED_OBJECTIVE
    assert not np.array_equal(result.latents[0], initial[0])


@pytest.mark.parametrize("fault", ["bool", "missing", "wrong_axis", "bounds", "target"])
def test_should_refuse_invalid_mixed_inputs_before_the_energy_kernel(monkeypatch, fault):
    params, x, y, beta, spec = problem()
    latents = pc.feedforward_continuous_latents(params, x, spec)
    axis: Any = 3
    if fault == "bool":
        axis = True
    elif fault == "missing":
        axis = None
    elif fault == "wrong_axis":
        axis = 2
    elif fault == "bounds":
        spec = replace(spec, lower_bounds=(-1.0, -1.0, -1.0, -0.5))
    else:
        y[0, 3] = 0.0

    def forbidden(*args, **kwargs):
        pytest.fail("invalid gripper input reached the energy kernel")

    monkeypatch.setattr(pc, "_evaluate", forbidden)
    with pytest.raises(ValueError, match="gripper"):
        pc.evaluate_continuous_pc_mixed(params, x, y, latents, beta, spec, binary_gripper_axis=axis)
