"""Match the cooperative construction observer's supported interpreter."""

import sys

import pytest


requires_construction_profile = pytest.mark.skipif(
    sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 14),
    reason="construction observer requires its declared CPython 3.14 opcode profile",
)
