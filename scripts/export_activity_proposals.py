"""Locate saved P6.12 proposal, rollback and parent-selector activity.

Use a physical, quiescent runs directory and a new disjoint output folder.
Keep any partial files on refusal. The completion manifest is written last.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from scripts import confirmation_activity_view as admission
from scripts.confirmation_cost_index import _encode
from scripts.export_development_ledger import (
    _check_destination,
    _directory,
    _identity,
    _json,
    _write,
)
from scripts.proposal_tables import render_csv, render_index
from src.app.historical_activity import PINS
from src.app.historical_proposals import build_rows

ROW_COUNT = 3_650
CSV_LIMIT = 1024 * 1024
INDEX_LIMIT = 32 * 1024
MANIFEST_LIMIT = 16 * 1024


def export(runs_dir: Path, output_dir: Path) -> None:
    """Bind the pair before projection and again before publishing its receipt."""
    _check_destination(runs_dir, output_dir)
    # Reuse the original activity admission. Its independent file ceiling
    # covers this pair and it retains one matched immutable buffer.
    pins = admission._plan()
    if pins != PINS:
        raise ValueError("activity pin declaration differs")
    inputs = {name: {"bytes": size, "sha256": digest} for name, (size, digest) in pins.items()}
    rows = build_rows(admission._read_pair(runs_dir, pins.copy(), retain=True))
    if (
        type(rows) is not list
        or len(rows) != ROW_COUNT
        or any(type(row) is not dict for row in rows)
    ):
        raise ValueError("incomplete original decision ledger")
    files = {
        "proposals.csv": _encode(render_csv(rows), CSV_LIMIT),
        "index.md": _encode(render_index(rows), INDEX_LIMIT),
    }
    manifest = _json(
        {
            "schema": "p612-activity-proposals-v1",
            "inputs": inputs,
            "outputs": {name: _identity(body) for name, body in files.items()},
            "python": sys.version.split()[0],
        }
    )
    if len(manifest) > MANIFEST_LIMIT:
        raise ValueError("activity proposals manifest exceeds byte limit")

    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, body in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, body)
    late = admission._read_pair(runs_dir, pins.copy(), retain=False)
    if type(late) is not dict or late or pins != PINS or pins != admission.PINS:
        raise ValueError("completion verification differs from admission")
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
        parser.exit(2, f"activity proposals refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
