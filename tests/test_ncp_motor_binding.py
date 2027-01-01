"""Invented value projections. No native circuit, feature generation, fit or saved report."""

from dataclasses import replace
from hashlib import sha256
from math import copysign

import numpy as np
import pytest

from src.core.ncp_comparison import NcpArmDeclaration, NcpConditions
from src.core.ncp_motor_binding import bind_ncp_motors

# Independent wire examples. No production packing, digest helper or float
# serialization generates the expected coefficient bytes.
_A = (1.0, -2.0, 0.5, -0.0, 0.25)
_B = (-1.0, 0.0, 4.0, 0.25, -0.5)
_A_BYTES = bytes.fromhex(
    "000000000000f03f 00000000000000c0 000000000000e03f 0000000000000080 000000000000d03f"
)
_B_BYTES = bytes.fromhex(
    "000000000000f0bf 0000000000000000 0000000000001040 000000000000d03f 000000000000e0bf"
)
_A_ID = sha256(b"circadian/ncp/motor/v1\x00" + _A_BYTES).hexdigest()
_B_ID = sha256(b"circadian/ncp/motor/v1\x00" + _B_BYTES).hexdigest()


def _inputs():
    # One eligible positive switch breaks the reciprocal pair into a path.
    internal = np.zeros((12, 12), dtype=np.int8)
    internal[10, 2] = internal[5, 7] = 1
    internal[2, 10] = -1
    sensory = np.zeros((3, 12), dtype=np.int8)
    sensory[1, 4] = -1
    switched = internal.copy()
    switched[10, 2] = switched[5, 7] = 0
    switched[10, 7] = switched[5, 2] = 1
    original_id = sha256(internal.tobytes() + sensory.tobytes()).hexdigest()
    control_id = sha256(switched.tobytes() + sensory.tobytes()).hexdigest()
    plan = NcpConditions(
        source_sha256="1" * 64,
        wheel_sha256="2" * 64,
        installed_tree_sha256="3" * 64,
        runtime_sha256="4" * 64,
        solver_sha256="5" * 64,
        unit_order_sha256="6" * 64,
        reset_sha256="7" * 64,
        observations_sha256="8" * 64,
        split_sha256="9" * 64,
        teacher_sha256="a" * 64,
        readout_rule_sha256="b" * 64,
        command_units=(10, 2, 5, 7),
        switch_seed=47,
        ncps_version="1.0.1",
        wiring_seed=28,
        torch_seed=28,
        solver_unfolds=6,
        elapsed_tick=1.0,
        device="cpu",
        precision="float32",
        ridge=0.01,
    )
    original = NcpArmDeclaration(
        role="original",
        conditions=replace(plan),
        mask_sha256=original_id,
        core_before_sha256="c" * 64,
        core_after_sha256="c" * 64,
        trainable_core_parameters=0,
        core_updates=0,
        motor_fit_role="TRAIN",
        motor_fits=1,
        motor_rows=12,
        motor_coefficients=5,
        fitted_motor_sha256=_A_ID,
    )
    control = replace(original, role="control", mask_sha256=control_id, fitted_motor_sha256=_B_ID)
    return dict(
        internal=internal,
        sensory=sensory,
        expected=plan,
        original_sha256=original_id,
        control_sha256=control_id,
        non_wiring_core_sha256="c" * 64,
        arms=(original, control),
        original_motor=dict(motor_weights=list(_A), fitted_motor_bytes=40),
        control_motor=dict(motor_weights=list(_B), fitted_motor_bytes=40),
    )


def test_two_literal_wire_examples_bind_in_producer_order_and_detach():
    inputs = _inputs()
    bound = bind_ncp_motors(**inputs)
    inputs["original_motor"]["motor_weights"][0] = -11.0
    inputs["control_motor"]["motor_weights"].clear()
    assert bound.original == _A and bound.control == _B
    assert copysign(1.0, bound.original[3]) == -1.0
    assert bound.declarations.motor_sha256 == (_A_ID, _B_ID)
    assert bound.declarations.conditions.command_units == (10, 2, 5, 7)
    assert bound.declarations.source_authenticity == "unverified"
    assert bound.declarations.installed_resource_identity == "unverified"


def test_equal_head_values_are_legal_under_separate_arm_declarations():
    inputs = _inputs()
    original, control = inputs["arms"]
    inputs["arms"] = (original, replace(control, fitted_motor_sha256=_A_ID))
    inputs["control_motor"]["motor_weights"] = list(_A)
    result = bind_ncp_motors(**inputs)
    assert result.original == result.control == _A


@pytest.mark.parametrize(
    "index,replacement",
    [(0, 1.0000000000000002), (1, 2.0), (2, -0.5), (3, 0.0), (4, -0.25)],
)
def test_each_original_position_is_bound_even_for_one_ulp_or_signed_zero(index, replacement):
    inputs = _inputs()
    inputs["original_motor"]["motor_weights"][index] = replacement
    with pytest.raises(ValueError, match="original motor values"):
        bind_ncp_motors(**inputs)


@pytest.mark.parametrize("change", ["swapped", "reordered", "other_bias", "untagged"])
def test_arm_and_in_arm_order_and_versioned_encoding_are_fixed(change):
    inputs = _inputs()
    original, control = inputs["arms"]
    if change == "swapped":
        inputs["original_motor"], inputs["control_motor"] = (
            inputs["control_motor"],
            inputs["original_motor"],
        )
    elif change == "reordered":
        inputs["control_motor"]["motor_weights"][:2] = [0.0, -1.0]
    elif change == "other_bias":
        inputs["control_motor"]["motor_weights"][4] = -0.25
    else:
        inputs["arms"] = (
            original,
            replace(control, fitted_motor_sha256=sha256(_B_BYTES).hexdigest()),
        )
    with pytest.raises(ValueError, match="motor values"):
        bind_ncp_motors(**inputs)


@pytest.mark.parametrize(
    "value",
    [True, 1, "1.0", np.float32(1.0), np.float64(1.0), float("nan"), float("inf")],
)
def test_do_not_coerce_or_accept_nonfinite_coefficients(value):
    inputs = _inputs()
    inputs["control_motor"]["motor_weights"][0] = value
    with pytest.raises(ValueError, match="finite native floats"):
        bind_ncp_motors(**inputs)


@pytest.mark.parametrize("length", [0, 4, 6])
def test_weight_count_must_match_the_fixed_motor_width(length):
    inputs = _inputs()
    inputs["original_motor"]["motor_weights"] = [0.0] * length
    with pytest.raises(ValueError, match="list of five"):
        bind_ncp_motors(**inputs)


@pytest.mark.parametrize("size", [20, 40.0])
def test_native_precision_or_float_count_cannot_replace_byte_count(size):
    inputs = _inputs()
    inputs["control_motor"]["fitted_motor_bytes"] = size
    with pytest.raises(ValueError, match="40 coefficient bytes"):
        bind_ncp_motors(**inputs)


def test_only_projected_fields_are_accepted():
    inputs = _inputs()
    inputs["original_motor"]["outcome"] = 1.0
    with pytest.raises(ValueError, match="exactly"):
        bind_ncp_motors(**inputs)


def test_readout_agreement_cannot_bypass_sensory_mask_replay():
    inputs = _inputs()
    inputs["sensory"][1, 4] = 1
    with pytest.raises(ValueError, match="planned identities"):
        bind_ncp_motors(**inputs)


def test_readout_agreement_cannot_hide_a_second_fit():
    inputs = _inputs()
    original, control = inputs["arms"]
    inputs["arms"] = (original, replace(control, motor_fits=2))
    with pytest.raises(ValueError, match="motor fit count"):
        bind_ncp_motors(**inputs)
