from __future__ import annotations

import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config: pytest.Config) -> int | None:
    """Bound collection and lifetime RSS for ordinary Windows full-suite runs."""
    invocation = config.invocation_params
    entry = Path(sys.argv[0])
    pytest_cli = entry.stem in {"pytest", "py.test"} or (
        entry.name == "__main__.py" and entry.parent.name == "pytest"
    )
    if (
        sys.platform != "win32"
        or not pytest_cli
        or invocation.dir != PROJECT_ROOT
        or invocation.args not in ((), ("-q",))
        or list(invocation.args) != sys.argv[1:]
        or os.environ.get("PYTEST_ADDOPTS")
        or os.environ.get("PYTEST_PLUGINS")
    ):
        return None

    # Why: collection alone can exceed absolute process peaks before a test runs.
    # Explicit paths in each child keep pytest's configured markers and prevent recursion.
    files = sorted(Path("tests").rglob("test_*.py"))
    batch_size = 24
    if len(files) <= batch_size:
        return None

    status = 0
    for start in range(0, len(files), batch_size):
        batch = files[start : start + batch_size]
        print(f"pytest files {start + 1}-{start + len(batch)} of {len(files)}", flush=True)
        result = subprocess.run([sys.executable, "-m", "pytest", *invocation.args, *batch])
        if result.returncode == pytest.ExitCode.INTERRUPTED:
            return result.returncode
        if result.returncode:
            status = result.returncode
    return status


@pytest.fixture(scope="module")
def torch():
    """Skip only absent Torch so broken native installations still fail."""
    if find_spec("torch") is None:
        pytest.skip("requires the optional native PyTorch dependency")
    from src.shared.torch_runtime import require_torch

    return require_torch()
