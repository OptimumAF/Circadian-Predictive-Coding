"""Materialize the original frozen source bytes for provenance-only tests."""

from pathlib import Path

from recorded_driver_paths import RUN_DRIVERS
from src.infra import continual_confirmation_scoring_bindings as scoring


REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHIVED = RUN_DRIVERS / "frozen-confirmation-sources"


def materialize_confirmation_sources(root: Path, extra: tuple[str, ...] = ()) -> Path:
    required = (
        set(scoring.PRIOR_SOURCE_SHA256)
        | set(scoring.ADDITIONAL_SOURCE_SHA256)
        | set(scoring.OWN_SOURCE_PATHS)
        | set(extra)
    )
    return materialize_frozen_sources(root, required)


def materialize_frozen_sources(root: Path, required: set[str]) -> Path:
    for name in sorted(required):
        destination = root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        archived = ARCHIVED / (name + ".txt")
        path = archived if archived.is_file() else REPO_ROOT / name
        destination.write_bytes(path.read_bytes())
    return root
