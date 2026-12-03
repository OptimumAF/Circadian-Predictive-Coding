"""Check availability of a named local artifact before verifying its contents."""

from pathlib import Path

import pytest


def retained_artifact(path: Path) -> Path:
    try:
        path.stat()
    except FileNotFoundError:
        pytest.skip(f"retained artifact is unavailable: {path.parent.name}/{path.name}")
    return path
