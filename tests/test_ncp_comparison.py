"""Invented masks, digest strings and declarations only. No optional package or task."""

from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from src.core.ncp_comparison import NcpArmDeclaration, NcpConditions, reconcile_ncp_pair


def _id(name: str) -> str:
    # These hash literal labels, never release artifacts or measurements.
    return sha256(("invented:" + name).encode("ascii")).hexdigest()


def _inputs():
    # One reciprocal pair becomes a path. The two negative edges share an endpoint.
    internal = np.zeros((12, 12), dtype=np.int8)
    internal[0, 3] = internal[6, 11] = 1
    internal[3, 0] = internal[0, 6] = internal[4, 5] = -1
    sensory = np.zeros((3, 12), dtype=np.int8)
    sensory[2, 8] = -1
    expected_control = internal.copy()
    expected_control[0, 3] = expected_control[6, 11] = 0
    expected_control[0, 11] = expected_control[6, 3] = 1
    original = sha256(internal.tobytes() + sensory.tobytes()).hexdigest()
    control = sha256(expected_control.tobytes() + sensory.tobytes()).hexdigest()
    design = NcpConditions(
        source_sha256=_id("source"),
        wheel_sha256=_id("release wheel"),
        installed_tree_sha256=_id("installed files"),
        runtime_sha256=_id("runtime"),
        solver_sha256=_id("solver"),
        unit_order_sha256=_id("unit order"),
        reset_sha256=_id("reset"),
        observations_sha256=_id("observations"),
        split_sha256=_id("split"),
        teacher_sha256=_id("teacher"),
        readout_rule_sha256=_id("readout"),
        command_units=(0, 3, 6, 11),
        switch_seed=113,
        ncps_version="1.0.1",
        wiring_seed=28,
        torch_seed=28,
        solver_unfolds=6,
        elapsed_tick=1.0,
        device="cpu",
        precision="float32",
        ridge=0.01,
    )
    original_arm = NcpArmDeclaration(
        role="original",
        conditions=replace(design),
        mask_sha256=original,
        core_before_sha256=_id("dynamics"),
        core_after_sha256=_id("dynamics"),
        trainable_core_parameters=0,
        core_updates=0,
        motor_fit_role="TRAIN",
        motor_fits=1,
        motor_rows=12,
        motor_coefficients=5,
        fitted_motor_sha256=_id("head A"),
    )
    control_arm = replace(
        original_arm,
        role="control",
        conditions=replace(design),
        mask_sha256=control,
        fitted_motor_sha256=_id("head B"),
    )
    return dict(
        internal=internal,
        sensory=sensory,
        expected=design,
        original_sha256=original,
        control_sha256=control,
        non_wiring_core_sha256=_id("dynamics"),
        arms=(original_arm, control_arm),
    )


def test_recomputed_ordered_pair_passes_only_as_unverified_declarations():
    inputs = _inputs()
    result = reconcile_ncp_pair(**inputs)
    inputs["sensory"][2, 8] = 0
    inputs["internal"].fill(0)
    assert result.topology.sensory[2][8] == -1
    assert result.topology.original[0][3] == 1 and result.topology.control[0][11] == 1
    assert result.topology.changed_edges == ((0, 3), (0, 11), (6, 3), (6, 11))
    assert result.topology.seed == 113
    assert result.topology.command_units == (0, 3, 6, 11)
    assert result.motor_sha256 == (_id("head A"), _id("head B"))
    assert result.shared_core_sha256 == _id("dynamics")
    assert result.source_authenticity == result.installed_resource_identity == "unverified"


def test_equal_solved_values_may_be_declared_for_two_independently_fitted_heads():
    inputs = _inputs()
    a, b = inputs["arms"]
    inputs["arms"] = (a, replace(b, fitted_motor_sha256=a.fitted_motor_sha256))
    result = reconcile_ncp_pair(**inputs)
    assert result.motor_sha256[0] == result.motor_sha256[1]


@pytest.mark.parametrize(
    "change",
    [
        dict(source_sha256=_id("other source")),
        dict(wheel_sha256=_id("new package")),
        dict(installed_tree_sha256=_id("foreign file")),
        dict(runtime_sha256=_id("second process")),
        dict(solver_sha256=_id("other solver")),
        dict(unit_order_sha256=_id("relabel")),
        dict(reset_sha256=_id("continued states")),
        dict(observations_sha256=_id("new observations")),
        dict(split_sha256=_id("reassigned rows")),
        dict(teacher_sha256=_id("other teacher")),
        dict(readout_rule_sha256=_id("other recipe")),
        dict(command_units=(11, 6, 3, 0)),
        dict(switch_seed=114),
        dict(elapsed_tick=True),
        dict(precision="float64"),
        dict(solver_unfolds=6.0),
        dict(ridge=0.0),
    ],
)
def test_control_cannot_change_an_expected_binding(change):
    inputs = _inputs()
    a, b = inputs["arms"]
    inputs["arms"] = (a, replace(b, conditions=replace(b.conditions, **change)))
    with pytest.raises(ValueError):
        reconcile_ncp_pair(**inputs)


@pytest.mark.parametrize(
    "change",
    [
        dict(core_before_sha256=_id("other initial core")),
        dict(core_after_sha256=_id("drifted core")),
        dict(trainable_core_parameters=False),
        dict(core_updates=1),
        dict(motor_fit_role="development"),
        dict(motor_fits=1.0),
        dict(motor_rows=13),
        dict(motor_coefficients=4),
        dict(fitted_motor_sha256="unknown"),
    ],
)
def test_core_or_fit_drift_is_rejected_even_if_both_arms_report_it(change):
    inputs = _inputs()
    inputs["arms"] = tuple(replace(row, **change) for row in inputs["arms"])
    with pytest.raises(ValueError):
        reconcile_ncp_pair(**inputs)


@pytest.mark.parametrize("fault", ["swapped", "duplicate", "missing", "same_mask"])
def test_preserve_the_role_and_mask_of_each_arm(fault):
    inputs = _inputs()
    a, b = inputs["arms"]
    inputs["arms"] = {
        "swapped": (b, a),
        "duplicate": (a, a),
        "missing": (a,),
        "same_mask": (a, replace(b, mask_sha256=a.mask_sha256)),
    }[fault]
    with pytest.raises(ValueError):
        reconcile_ncp_pair(**inputs)


def test_matching_missing_installation_placeholder_is_still_missing():
    inputs = _inputs()
    unknown = replace(inputs["expected"], installed_tree_sha256="0" * 64)
    inputs["expected"] = unknown
    inputs["arms"] = tuple(replace(row, conditions=unknown) for row in inputs["arms"])
    with pytest.raises(ValueError, match="installed_tree_sha256"):
        reconcile_ncp_pair(**inputs)


@pytest.mark.parametrize("fault", ["changed_sensory", "unavailable", "bad_shape"])
def test_supplied_controls_need_a_realizable_pinned_switch(fault):
    inputs = _inputs()
    if fault == "changed_sensory":
        inputs["sensory"][2, 8] = 1
    elif fault == "unavailable":
        inputs["internal"].fill(0)
    else:
        inputs["internal"] = inputs["internal"][:-1]
    with pytest.raises(ValueError):
        reconcile_ncp_pair(**inputs)
