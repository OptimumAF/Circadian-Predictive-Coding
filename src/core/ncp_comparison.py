"""Reconcile two supplied NCP declarations, without opening a file or native runtime.

The caller supplies a separate design and ordered expected mask identities.
Only the mask digests can be recomputed here. The other identities are claims,
including the source, release, installed files, parameters and fitted heads.
"""

from dataclasses import dataclass, field
import re
from typing import Literal

import numpy as np

from src.core.ncp_topology import NcpTopologyPair, build_ncp_topology_pair


@dataclass(frozen=True, slots=True)
class NcpConditions:
    """Shared resource, dynamics and evaluation declarations for both arms."""

    source_sha256: str
    wheel_sha256: str
    installed_tree_sha256: str
    runtime_sha256: str
    solver_sha256: str
    unit_order_sha256: str
    reset_sha256: str
    observations_sha256: str
    split_sha256: str
    teacher_sha256: str
    readout_rule_sha256: str
    command_units: tuple[int, ...]
    switch_seed: int
    ncps_version: str
    wiring_seed: int
    torch_seed: int
    solver_unfolds: int
    elapsed_tick: float
    device: str
    precision: str
    ridge: float


@dataclass(frozen=True, slots=True)
class NcpArmDeclaration:
    """The motor readout can differ. The declared non-wiring core must stay fixed."""

    role: Literal["original", "control"]
    conditions: NcpConditions
    mask_sha256: str
    core_before_sha256: str
    core_after_sha256: str
    trainable_core_parameters: int
    core_updates: int
    motor_fit_role: str
    motor_fits: int
    motor_rows: int
    motor_coefficients: int
    fitted_motor_sha256: str


@dataclass(frozen=True, slots=True)
class NcpDeclarationMatch:
    """A synthetic consistency result, never an authority to load or run a model."""

    topology: NcpTopologyPair
    conditions: NcpConditions
    shared_core_sha256: str
    motor_sha256: tuple[str, str]
    source_authenticity: Literal["unverified"] = field(default="unverified", init=False)
    installed_resource_identity: Literal["unverified"] = field(default="unverified", init=False)


def _digest(value: str, name: str) -> None:
    if type(value) is not str or re.fullmatch("[0-9a-f]{64}", value) is None or value == "0" * 64:
        raise ValueError(f"missing or malformed SHA-256 for {name}")


def _fixed(actual: object, expected: object, name: str) -> None:
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"unexpected {name}")


def _conditions(value: NcpConditions) -> None:
    if type(value) is not NcpConditions:
        raise ValueError("expected NCP conditions")
    for name in (
        "source_sha256",
        "wheel_sha256",
        "installed_tree_sha256",
        "runtime_sha256",
        "solver_sha256",
        "unit_order_sha256",
        "reset_sha256",
        "observations_sha256",
        "split_sha256",
        "teacher_sha256",
        "readout_rule_sha256",
    ):
        _digest(getattr(value, name), name)
    if value.installed_tree_sha256 == value.wheel_sha256:
        raise ValueError("installed tree requires its own identity beyond the wheel hash")
    units = value.command_units
    if (
        type(units) is not tuple
        or len(units) != 4
        or any(type(unit) is not int or not 0 <= unit < 12 for unit in units)
        or len(set(units)) != 4
    ):
        raise ValueError("invalid command unit order")
    if type(value.switch_seed) is not int or not 0 <= value.switch_seed < 2**32:
        raise ValueError("expected a uint32 switch seed")
    # Recipe constants match the declared frozen #560 task. They do not
    # attest that any of these values were used by a particular installation.
    _fixed(value.ncps_version, "1.0.1", "ncps version")
    _fixed(value.wiring_seed, 28, "wiring seed")
    _fixed(value.torch_seed, 28, "Torch seed")
    _fixed(value.solver_unfolds, 6, "solver unfolds")
    _fixed(value.elapsed_tick, 1.0, "elapsed tick")
    _fixed(value.device, "cpu", "device")
    _fixed(value.precision, "float32", "native precision")
    _fixed(value.ridge, 0.01, "motor penalty")


def _arm(
    row: NcpArmDeclaration,
    role: str,
    conditions: NcpConditions,
    mask: str,
    core: str,
) -> None:
    if type(row) is not NcpArmDeclaration:
        raise ValueError("expected an NCP arm declaration")
    _fixed(row.role, role, "arm order")
    _conditions(row.conditions)
    if row.conditions != conditions:
        raise ValueError("arm differs from the common comparison plan")
    _fixed(row.mask_sha256, mask, "arm mask identity")
    _fixed(row.core_before_sha256, core, "initial non-wiring core")
    _fixed(row.core_after_sha256, core, "final non-wiring core")
    _fixed(row.trainable_core_parameters, 0, "trainable core parameters")
    _fixed(row.core_updates, 0, "core updates")
    _fixed(row.motor_fit_role, "TRAIN", "motor label role")
    _fixed(row.motor_fits, 1, "motor fit count")
    _fixed(row.motor_rows, 12, "teacher labels")
    _fixed(row.motor_coefficients, 5, "motor coefficient count")
    _digest(row.fitted_motor_sha256, "fitted motor")


def reconcile_ncp_pair(
    internal: np.ndarray,
    sensory: np.ndarray,
    *,
    expected: NcpConditions,
    original_sha256: str,
    control_sha256: str,
    non_wiring_core_sha256: str,
    arms: tuple[NcpArmDeclaration, NcpArmDeclaration],
) -> NcpDeclarationMatch:
    """Refuse changes to the specified control or any common arm condition.

    Only literal synthetic inputs are in scope. Independent source, installed
    resource, parameter mapping and execution evidence are separate requirements.
    """
    _conditions(expected)
    _digest(original_sha256, "original mask")
    _digest(control_sha256, "control mask")
    _digest(non_wiring_core_sha256, "shared non-wiring core")
    if original_sha256 == control_sha256:
        raise ValueError("control must change topology")
    if type(arms) is not tuple or len(arms) != 2:
        raise ValueError("expected exactly two ordered arms")
    original, control = arms
    _arm(original, "original", expected, original_sha256, non_wiring_core_sha256)
    _arm(control, "control", expected, control_sha256, non_wiring_core_sha256)

    # A public NcpTopologyPair constructor alone cannot establish a legal switch.
    pair = build_ncp_topology_pair(
        internal, sensory, command_units=expected.command_units, seed=expected.switch_seed
    )
    if (pair.original_sha256, pair.control_sha256) != (original_sha256, control_sha256):
        raise ValueError("supplied masks do not reproduce both planned identities")
    return NcpDeclarationMatch(
        pair,
        expected,
        non_wiring_core_sha256,
        (original.fitted_motor_sha256, control.fitted_motor_sha256),
    )
