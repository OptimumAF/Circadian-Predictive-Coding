"""Path to the exact qualified context-head report shipped with the example."""

from pathlib import Path


CONTEXT_HEAD_SOURCE = (
    Path(__file__).resolve().parents[1] / "examples/context_head_source/source.json"
)
