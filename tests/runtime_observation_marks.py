"""Preconditions for actual process observations, never for pure validators."""

import ctypes
import sys

import pytest

WINDOWS_64 = sys.platform == "win32" and ctypes.sizeof(ctypes.c_void_p) == 8
CPYTHON_311 = sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 11)

# Use a fixed interpreter boundary. A foreign entry on the measured interpreter
# must fail the test, never turn it into a skip based on observed membership.
requires_complete_observation = pytest.mark.skipif(
    not WINDOWS_64 or CPYTHON_311,
    reason=(
        "complete native observations require 64-bit Windows and a module-only "
        "baseline (CPython 3.11 registers opaque typing aliases)"
    ),
)

# Match RuntimeExecutionGuard._preflight. A missing cleanup API on the
# measured build must fail the measurement, even when the version matches.
requires_measured_monitoring = pytest.mark.skipif(
    not WINDOWS_64 or sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 14),
    reason="the installed guard measurement requires CPython 3.14 on 64-bit Windows",
)
