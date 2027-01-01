"""Export the six pinned historical P6.3 sleep development records to a new local directory.

Use isolated source and destination trees. Preserve partial files on refusal.
"""

from pathlib import Path

from scripts.export_p63_sleep_preflight import _export, _main
from scripts.p63_development_page import draw_page
from src.app.historical_sleep_development import PINS, build_view


OUTPUT_LIMIT = 8 * 1024 * 1024
_INPUT_LIMIT = 133_950


def export(runs_dir: Path, output_dir: Path) -> None:
    """Bind only the development triples, projection and page to the shared writer."""
    _export(
        runs_dir,
        output_dir,
        pins=PINS,
        input_limit=_INPUT_LIMIT,
        output_limit=OUTPUT_LIMIT,
        project=build_view,
        draw=draw_page,
        schema="p63-sleep-development-export-v1",
    )


def main() -> int:
    return _main(export, __doc__)


if __name__ == "__main__":
    raise SystemExit(main())
