"""Export the historical P6.12b2a confirmation activity to a fresh physical directory.

Keep the input and output trees disjoint and quiescent. Preserve any partial
files after a refusal. Only a successful export writes the completion manifest.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import sys

from scripts.activity_table import render
from scripts.check_p63_saved_identities import Plan, _read_once
from scripts.export_development_ledger import (
    _check_destination,
    _directory,
    _identity,
    _json,
    _write,
)
from src.app.historical_activity import PINS, build_view

_FILENAMES = (
    "p612-confirmation-activity.result.json",
    "p612-confirmation-activity-repeat.result.json",
)
_FIELDS = {"pins", "coverage", "scope", "decisions", "cells", "replay_offers"}
JSON_LIMIT = 4 * 1024**2
MARKDOWN_LIMIT = 32_768


def _plan() -> Plan:
    plan = PINS.copy()
    original, repeat = _FILENAMES
    if plan.keys() != set(_FILENAMES) or plan[original] != plan[repeat]:
        raise ValueError("expected the two matching activity pins")
    for count, digest in plan.values():
        if type(count) is not int or not 0 < count <= 36_742_525:
            raise ValueError("invalid activity file size")
        if type(digest) is not str or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("invalid activity SHA-256")
    return plan


def _read_pair(runs_dir: Path, plan: Plan, *, retain: bool) -> dict[str, bytes]:
    """Check each complete file and keep only one immutable copy of the matched bytes."""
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
        if offset != count or digest.hexdigest() != expected:
            raise ValueError("activity source pin mismatch")
    return dict.fromkeys(_FILENAMES, bytes(raw)) if retain else {}


def export(runs_dir: Path, output_dir: Path) -> None:
    """Release the manifest only after checking both files again after the two writes."""
    _check_destination(runs_dir, output_dir)
    plan = _plan()
    inputs = {name: {"bytes": count, "sha256": digest} for name, (count, digest) in plan.items()}
    view = build_view(_read_pair(runs_dir, plan, retain=True))
    if view.keys() != _FIELDS or view["pins"] != inputs:
        raise ValueError("unexpected public activity fields or identities")
    numbers = _json(view)
    if not numbers or len(numbers) > JSON_LIMIT:
        raise ValueError("invalid activity JSON length")
    table = render(view)
    if type(table) is not str or not table.strip() or not table.endswith("\n") or "\r" in table:
        raise ValueError("expected a nonempty LF-terminated activity table")
    markdown = table.encode("utf-8")
    if len(markdown) > MARKDOWN_LIMIT or markdown.endswith(b"\n\n"):
        raise ValueError("invalid activity table length or terminator")

    files = {"activity.json": numbers, "activity.md": markdown}
    manifest = _json(
        {
            "schema": "p612-confirmation-activity-export-v1",
            "inputs": inputs,
            "outputs": {name: _identity(data) for name, data in files.items()},
            "python": sys.version.split()[0],
        }
    )
    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, data in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, data)
    _read_pair(runs_dir, plan, retain=False)
    if not os.path.samestat(folder, _directory(output_dir)):
        raise ValueError("destination changed before manifest")
    _write(output_dir / "manifest.json", manifest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        export(args.runs_dir, args.output_dir)
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(2, f"confirmation activity refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
