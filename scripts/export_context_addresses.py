"""Locate shared P6.11 contexts in the accepted cost inspection and its repeat.

Supply a physical runs directory and a fresh, disjoint destination. Keep both
trees quiescent. Preserve any partial files if the completion check fails.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from scripts.confirmation_cost_index import _encode
from scripts.context_address_files import MEMBERS, PINS, verify
from scripts.context_address_tables import render_csv, render_index
from scripts.export_development_ledger import (
    _check_destination,
    _directory,
    _identity,
    _json,
    _write,
)
from src.app.historical_context_addresses import build_rows

ROW_COUNT = 60
CSV_LIMIT = 64 * 1024
INDEX_LIMIT = 32 * 1024
MANIFEST_LIMIT = 16 * 1024


def _buffers(runs_dir: Path, *, retain: bool) -> tuple[bytearray, bytes]:
    bodies = verify(runs_dir, retain=retain)
    if type(bodies) is not tuple or len(bodies) != 2:
        raise ValueError("expected an inspection and a compact input")
    full, compact = bodies
    if type(full) is not bytearray or type(compact) is not bytes:
        raise ValueError("invalid cost buffer types")
    if retain:
        original, _, report = MEMBERS
        if len(full) != PINS[original][0] or len(compact) != PINS[report][0]:
            raise ValueError("incomplete cost buffers")
    elif full or compact:
        raise ValueError("completion verification retained unexpected content")
    return full, compact


def export(runs_dir: Path, output_dir: Path) -> None:
    """Publish the manifest only after both tables close and all three pins pass again."""
    _check_destination(runs_dir, output_dir)
    original, repeat, _ = MEMBERS
    if PINS.keys() != set(MEMBERS) or PINS[original] != PINS[repeat]:
        raise ValueError("expected equal inspections and one compact report")
    pins = PINS.copy()
    full, compact = _buffers(runs_dir, retain=True)
    rows = build_rows(full, compact)
    del full, compact
    if (
        type(rows) is not list
        or len(rows) != ROW_COUNT
        or any(type(row) is not dict for row in rows)
    ):
        raise ValueError("expected 60 context address rows")
    files = {
        "contexts.csv": _encode(render_csv(rows), CSV_LIMIT),
        "index.md": _encode(render_index(rows), INDEX_LIMIT),
    }
    inputs = {name: {"bytes": count, "sha256": digest} for name, (count, digest) in pins.items()}
    manifest = _json(
        {
            "schema": "p611-context-addresses-v1",
            "inputs": inputs,
            "outputs": {name: _identity(data) for name, data in files.items()},
            "python": sys.version.split()[0],
        }
    )
    if len(manifest) > MANIFEST_LIMIT:
        raise ValueError("context address manifest exceeds byte limit")

    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, data in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, data)
    _buffers(runs_dir, retain=False)
    if PINS != pins or not os.path.samestat(folder, _directory(output_dir)):
        raise ValueError("input declarations or destination changed before manifest")
    _write(output_dir / "manifest.json", manifest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        export(args.runs_dir, args.output_dir)
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(2, f"context addresses refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
