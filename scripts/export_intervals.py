"""Export the public historical P6.11 confirmation intervals from the accepted pair.

Keep the physical runs tree and the disjoint destination quiescent. Supply a
fresh output directory and preserve partial outputs if a late check fails.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import sys

from scripts.check_p63_saved_identities import Plan, _read_once
from scripts.export_development_ledger import (
    _check_destination,
    _directory,
    _encode_pages,
    _identity,
    _json,
    _version,
    _write,
)
from scripts.interval_pages import draw_pages
from src.app.historical_intervals import PINS, build_view

_FILENAMES = (
    "p611-confirmation-report/confirmation-report.result.json",
    "p611-confirmation-report-repeat/confirmation-report.result.json",
)
_PAGE_COUNT = 6
OUTPUT_LIMIT = 32 * 1024 * 1024


def _plan() -> Plan:
    plan = PINS.copy()
    original, repeat = _FILENAMES
    if set(plan) != set(_FILENAMES) or plan[original] != plan[repeat]:
        raise ValueError("expected the two matching confirmation report pins")
    # The P6.3 register's individual file ceiling is smaller than this confirmation report.
    for count, digest in plan.values():
        if type(count) is not int or not 0 < count <= 7_537_678:
            raise ValueError("invalid confirmation report size")
        if type(digest) is not str or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("invalid confirmation report SHA-256")
    return plan


def _pins(runs_dir: Path, plan: Plan, *, retain: bool) -> dict[str, bytes]:
    """Hash each file independently and share immutable storage for the admitted pair."""
    raw = bytearray()
    for name in _FILENAMES:
        count, expected = plan[name]
        digest = sha256()
        offset = 0

        def consume(chunk: bytes) -> None:
            nonlocal offset
            digest.update(chunk)
            if retain:
                if name == _FILENAMES[0]:
                    raw.extend(chunk)
                elif not raw.startswith(chunk, offset):
                    raise ValueError("repeat differs from original")
                offset += len(chunk)

        _read_once(runs_dir / name, (count,), consume)
        if digest.hexdigest() != expected:
            raise ValueError("confirmation report differs from the accepted SHA-256")
    return dict.fromkeys(_FILENAMES, bytes(raw)) if retain else {}


def export(runs_dir: Path, output_dir: Path) -> None:
    """Project only the public view and check both sources before the completion manifest."""
    _check_destination(runs_dir, output_dir)
    plan = _plan()
    inputs = {name: {"bytes": count, "sha256": digest} for name, (count, digest) in plan.items()}
    view = build_view(_pins(runs_dir, plan, retain=True))
    if view.get("pins") != inputs:
        raise ValueError("projected confirmation report source identities differ")
    numbers = _json(view)
    if len(numbers) > OUTPUT_LIMIT:
        raise ValueError("numerical confirmation report exceeds export limit")

    version = _version()
    pdf, svgs = _encode_pages(draw_pages(view), page_count=_PAGE_COUNT, limit=OUTPUT_LIMIT)
    del view
    if len(svgs) != _PAGE_COUNT:
        raise ValueError("expected six family SVG outputs")
    files = {"intervals.json": numbers, "intervals.pdf": pdf}
    for number, data in enumerate(svgs, 1):
        files[f"{number:02d}.svg"] = data
    if any(type(data) is not bytes or not data for data in files.values()):
        raise ValueError("empty or invalid confirmation report output")
    manifest = _json(
        {
            "schema": "p611-intervals-export-v1",
            "inputs": inputs,
            "outputs": {name: _identity(data) for name, data in files.items()},
            "page_count": _PAGE_COUNT,
            "python": sys.version.split()[0],
            "reportlab": version,
        }
    )
    if sum(map(len, files.values())) + len(manifest) > OUTPUT_LIMIT:
        raise ValueError("confirmation report export exceeds total byte limit")

    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, data in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, data)
    _pins(runs_dir, plan, retain=False)
    if not os.path.samestat(folder, _directory(output_dir)):
        raise ValueError("destination changed before manifest")
    _write(output_dir / "manifest.json", manifest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        export(args.runs_dir, args.output_dir)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(2, f"intervals export refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
