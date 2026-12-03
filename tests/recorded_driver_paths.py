"""Paths to the retained source copies used by pytest case suites."""

from pathlib import Path


RUN_DRIVERS = Path(__file__).resolve().parents[1] / "tools/pytest_recorded_drivers/artifacts/runs"
