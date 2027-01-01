"""Publish a row locator for the historical P6.11 intervals and unscored cost index.

Point --output-root at the physical parent of the two saved derivatives.
Keep both trees quiescent, choose a fresh disjoint output directory and
preserve any partial files after a late refusal.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from scripts.check_p63_saved_identities import _check_identity
from scripts.confirmation_cost_index import _encode
from scripts.export_development_ledger import (
    _check_destination,
    _directory,
    _identity,
    _json,
    _write,
)
from scripts.paired_cost_files import COSTS, INTERVALS, PINS, verify
from scripts.paired_cost_tables import render_csv, render_index
from src.app.historical_paired_costs import build_rows

CSV_LIMIT = 512 * 1024
INDEX_LIMIT = 32 * 1024
MANIFEST_LIMIT = 16 * 1024
ROW_COUNT = 580


def export(output_root: Path, output_dir: Path) -> None:
    """Check both public bundles at entry and after closing the CSV and index."""
    _check_destination(output_root, output_dir)
    pins = PINS.copy()
    payloads = {INTERVALS, COSTS}
    manifests = {name.rsplit("/", 1)[0] + "/manifest.json" for name in payloads}
    if len(pins) != 4 or pins.keys() != payloads | manifests:
        raise ValueError("expected two complete publication pairs")
    inputs = {}
    for name, (count, digest) in pins.items():
        _check_identity(count, digest)
        inputs[name] = {"bytes": count, "sha256": digest}

    bodies = verify(output_root, retain=True)
    if type(bodies) is not dict or bodies.keys() != payloads:
        raise ValueError("expected exactly two public payloads")
    for name, raw in bodies.items():
        if type(raw) is not bytes or _identity(raw) != inputs[name]:
            raise ValueError("admitted body differs from its publication identity")
    rows = build_rows(bodies[INTERVALS], bodies[COSTS])
    del bodies
    if (
        type(rows) is not list
        or len(rows) != ROW_COUNT
        or any(type(row) is not dict for row in rows)
    ):
        raise ValueError("expected a complete ordered contrast and seed ledger")

    files = {
        "pairs.csv": _encode(render_csv(rows), CSV_LIMIT),
        "index.md": _encode(render_index(rows), INDEX_LIMIT),
    }
    manifest = _json(
        {
            "schema": "p611-paired-costs-v1",
            "inputs": inputs,
            "outputs": {name: _identity(data) for name, data in files.items()},
            "python": sys.version.split()[0],
        }
    )
    if len(manifest) > MANIFEST_LIMIT:
        raise ValueError("paired cost manifest exceeds byte limit")

    _check_destination(output_root, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, data in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, data)
    late = verify(output_root, retain=False)
    if type(late) is not dict or late or pins != PINS:
        raise ValueError("completion verification differs from admission")
    if not os.path.samestat(folder, _directory(output_dir)):
        raise ValueError("destination changed before manifest")
    _write(output_dir / "manifest.json", manifest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        export(args.output_root, args.output_dir)
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(2, f"paired cost export refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
