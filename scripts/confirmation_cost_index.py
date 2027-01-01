"""Export the historical P6.11 unscored cost input as an ordered CSV and arm index.

Keep both physical trees disjoint and quiescent. Choose an unoccupied output
directory and preserve any partial export if the completion check fails.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys

from scripts.check_p63_saved_identities import _check_identity, _read_once
from scripts.cost_index import render_csv, render_index
from scripts.export_development_ledger import (
    _check_destination,
    _directory,
    _identity,
    _json,
    _write,
)
from src.app.historical_cost_input import PIN, build_rows

_INPUT = "p611-confirmation-report-cost-input.json"
CSV_LIMIT = 128 * 1024
INDEX_LIMIT = 32 * 1024


def _read(runs_dir: Path, count: int, expected: str, *, retain: bool) -> bytes:
    """Check physical identity and whole-file bytes without following any declared links."""
    digest = sha256()
    raw = bytearray()
    seen = 0

    def consume(chunk: bytes) -> None:
        nonlocal seen
        digest.update(chunk)
        seen += len(chunk)
        if retain:
            raw.extend(chunk)

    _read_once(runs_dir / _INPUT, (count,), consume)
    if seen != count or digest.hexdigest() != expected:
        raise ValueError("historical cost input differs from its pin")
    return bytes(raw)


def _encode(text: str, limit: int) -> bytes:
    if type(text) is not str or not text.strip() or text.startswith("\ufeff") or "\r" in text:
        raise ValueError("expected nonempty public text without BOM or CR")
    data = text.encode("utf-8")
    if not data.endswith(b"\n") or data.endswith(b"\n\n") or len(data) > limit:
        raise ValueError("unexpected cost export length or final LF")
    return data


def export(runs_dir: Path, output_dir: Path) -> None:
    """Bind the single compact input at admission and after both exclusive writes."""
    _check_destination(runs_dir, output_dir)
    count, expected = PIN
    _check_identity(count, expected)
    if count > 1_608_771:
        raise ValueError("cost input exceeds the accepted size")
    rows = build_rows(_read(runs_dir, count, expected, retain=True))
    files = {
        "costs.csv": _encode(render_csv(rows), CSV_LIMIT),
        "index.md": _encode(render_index(rows), INDEX_LIMIT),
    }
    manifest = _json(
        {
            "schema": "p611-cost-index-export-v1",
            "inputs": {_INPUT: {"bytes": count, "sha256": expected}},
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
    _read(runs_dir, count, expected, retain=False)
    if not os.path.samestat(folder, _directory(output_dir)):
        raise ValueError("destination changed before manifest")
    _write(output_dir / "manifest.json", manifest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        export(args.runs_dir, args.output_dir)
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(2, f"confirmation cost index refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
