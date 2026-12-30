from __future__ import annotations

import sys
from importlib.util import find_spec
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="module")
def torch():
    """Skip only absent Torch so broken native installations still fail."""
    if find_spec("torch") is None:
        pytest.skip("requires the optional native PyTorch dependency")
    from src.shared.torch_runtime import require_torch

    return require_torch()
