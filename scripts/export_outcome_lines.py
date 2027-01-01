"""Address both saved P6.10 outcome-cost tables using the accepted pure and v2 pairs.

Use a physical, quiescent runs tree and an unoccupied, disjoint destination.
Keep incomplete outputs after refusal. Only a final manifest marks completion.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys
from typing import Any

from scripts.confirmation_cost_index import _encode
from scripts.export_development_ledger import (
    _check_destination,
    _directory,
    _identity,
    _json,
    _write,
)
from scripts.outcome_line_files import (
    MAX_BYTES,
    MAX_FILE_BYTES,
    MEMBERS,
    RETAINED,
    plan,
    verify,
)
from scripts.outcome_line_tables import render_csv, render_index
from src.app.historical_outcome_provenance import build_rows

ROW_COUNT = 560
CSV_LIMIT = 192 * 1024
INDEX_LIMIT = 32 * 1024
MANIFEST_LIMIT = 16 * 1024
_Plan = dict[str, tuple[int, str]]


def _inputs(pins: _Plan) -> dict[str, dict[str, object]]:
    # Membership is by registered path. Neither a partial result of equal
    # identity nor a matching report from another directory can fill a slot.
    if type(pins) is not dict or len(pins) != 12 or tuple(pins) != MEMBERS:
        raise ValueError("expected complete published pure and v2 bundles")
    identities = {}
    total = 0
    for name, entry in pins.items():
        if type(entry) is not tuple or len(entry) != 2:
            raise ValueError("invalid outcome report identity")
        size, digest = entry
        if (
            type(size) is not int
            or not 0 < size <= MAX_FILE_BYTES
            or type(digest) is not str
            or re.fullmatch("[0-9a-f]{64}", digest) is None
        ):
            raise ValueError("invalid historical outcome count or digest")
        identities[name] = {"bytes": size, "sha256": digest}
        total += size
    if total > MAX_BYTES:
        raise ValueError("historical bundle exceeds admission budget")
    # The pure publications have two parts, the v2 publications four.
    # Requests and completion audits retain their own process identities.
    for first, repeat in ((0, 2), (1, 3), (6, 10), (7, 11)):
        if pins[MEMBERS[first]] != pins[MEMBERS[repeat]]:
            raise ValueError("result or Markdown publication differs from its repeat")
    return identities


def _rows(runs_dir: Path, pins: _Plan) -> list[dict[str, Any]]:
    # Supply copies so the original plan remains available for the manifest
    # and final pass. The plan owns identities, not the retained report bytes.
    admission = pins.copy()
    bodies = verify(runs_dir, admission, retain=True)
    if (
        admission != pins
        or type(bodies) is not dict
        or len(bodies) != 6
        or bodies.keys() != set(RETAINED)
    ):
        raise ValueError("unexpected retained outcome records")
    for name, body in bodies.items():
        count, digest = pins[name]
        if type(body) is not bytes or _identity(body) != {"bytes": count, "sha256": digest}:
            raise ValueError("retained outcome identity differs")
    rows = build_rows(admission, bodies)
    if (
        admission != pins
        or type(rows) is not list
        or len(rows) != ROW_COUNT
        or any(type(row) is not dict for row in rows)
    ):
        raise ValueError("invalid historical outcome addresses")
    return rows


def export(runs_dir: Path, output_dir: Path) -> None:
    """Verify both pairs twice, with no report buffers kept for the second pass."""
    _check_destination(runs_dir, output_dir)
    pins = plan()
    inputs = _inputs(pins)
    rows = _rows(runs_dir, pins)
    files = {
        "rows.csv": _encode(render_csv(rows), CSV_LIMIT),
        "index.md": _encode(render_index(rows), INDEX_LIMIT),
    }
    manifest = _json(
        {
            "schema": "p610-outcome-lines-v1",
            "inputs": inputs,
            "outputs": {name: _identity(raw) for name, raw in files.items()},
            "python": sys.version.split()[0],
        }
    )
    if len(manifest) > MANIFEST_LIMIT:
        raise ValueError("outcome lines manifest exceeds byte limit")

    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, body in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, body)

    late = verify(runs_dir, pins, retain=False)
    if type(late) is not dict or late or inputs != _inputs(pins):
        raise ValueError("completion check differs from admission")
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
        parser.exit(2, f"outcome lines export refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
