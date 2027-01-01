"""Check supplied five-value NCP readouts against two ordered declarations.

This pure adapter consumes only the projected motor fields and the synthetic
pair inputs. It cannot establish how a head was fitted or authorize a study.
"""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from struct import Struct

import numpy as np

from src.core.ncp_comparison import (
    NcpArmDeclaration,
    NcpConditions,
    NcpDeclarationMatch,
    reconcile_ncp_pair,
)

_DOMAIN = b"circadian/ncp/motor/v1\x00"
_LAYOUT = Struct("<5d")


@dataclass(frozen=True, slots=True)
class NcpMotorBinding:
    """Detached original and control values, with the underlying unverified claims."""

    declarations: NcpDeclarationMatch
    original: tuple[float, ...]
    control: tuple[float, ...]


def _bind_motor(record: object, expected_sha256: str, role: str) -> tuple[float, ...]:
    if (
        type(record) is not dict
        or len(record) != 2
        or any(type(key) is not str for key in record)
        or record.keys() != {"motor_weights", "fitted_motor_bytes"}
    ):
        raise ValueError(f"{role} requires exactly motor_weights and fitted_motor_bytes")
    size = record["fitted_motor_bytes"]
    if type(size) is not int or size != _LAYOUT.size:
        raise ValueError(f"{role} motor requires 40 coefficient bytes")
    weights = record["motor_weights"]
    if type(weights) is not list or len(weights) != 5:
        raise ValueError(f"{role} motor requires a list of five coefficients")
    # Snapshot before hashing so later edits to the input list cannot change
    # what the caller receives. Keep signed zeros and the original motor order.
    values = tuple(weights)
    if any(type(value) is not float or not isfinite(value) for value in values):
        raise ValueError(f"{role} motor requires finite native floats")
    if sha256(_DOMAIN + _LAYOUT.pack(*values)).hexdigest() != expected_sha256:
        raise ValueError(f"{role} motor values differ from the declared digest")
    return values


def bind_ncp_motors(
    internal: np.ndarray,
    sensory: np.ndarray,
    *,
    expected: NcpConditions,
    original_sha256: str,
    control_sha256: str,
    non_wiring_core_sha256: str,
    arms: tuple[NcpArmDeclaration, NcpArmDeclaration],
    original_motor: object,
    control_motor: object,
) -> NcpMotorBinding:
    """Rebuild the planned switch before checking both supplied motor projections.

    Use one two-field dictionary per role. The two fitted heads may be equal.
    The weights alone cannot establish TRAIN isolation, frozen native state or
    resource identity. Nothing here opens a receipt, runs a circuit or fits a head.
    """
    match = reconcile_ncp_pair(
        internal,
        sensory,
        expected=expected,
        original_sha256=original_sha256,
        control_sha256=control_sha256,
        non_wiring_core_sha256=non_wiring_core_sha256,
        arms=arms,
    )
    original, control = match.motor_sha256
    return NcpMotorBinding(
        match,
        _bind_motor(original_motor, original, "original"),
        _bind_motor(control_motor, control, "control"),
    )
