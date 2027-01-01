"""Publish the P6.12 support receipts in a fresh directory under a physical parent.

Keep the runs tree and destination quiescent and disjoint. The six result
identities come from the register alone. Preserve incomplete output on refusal.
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
from scripts.p612_receipt_files import MAX_BYTES, MEMBERS, RETAINED, plan, verify
from scripts.p612_receipt_tables import render_csv, render_index
from src.app.historical_p612_receipts import build_rows

CSV_LIMIT = 32 * 1024
INDEX_LIMIT = 16 * 1024
MANIFEST_LIMIT = 32 * 1024
_Plan = dict[str, tuple[int, str]]
_Identities = dict[str, dict[str, object]]


def _inventory(pins: _Plan) -> tuple[_Identities, _Identities]:
    if type(pins) is not dict or len(pins) != 39 or tuple(pins) != MEMBERS:
        raise ValueError("expected registered P6.12 membership")
    inputs: _Identities = {}
    results: _Identities = {}
    total = 0
    for name, pin in pins.items():
        if type(pin) is not tuple or len(pin) != 2:
            raise ValueError("invalid register entry")
        size, digest = pin
        if (
            type(size) is not int
            or size <= 0
            or type(digest) is not str
            or re.fullmatch("[0-9a-f]{64}", digest) is None
        ):
            raise ValueError("invalid byte count or digest")
        identity = {"bytes": size, "sha256": digest}
        if name.endswith(".result.json"):
            results[name] = identity
        else:
            inputs[name] = identity
            total += size
    if len(inputs) != 33 or tuple(inputs) != RETAINED or total > MAX_BYTES:
        raise ValueError("unexpected receipt scope or budget")
    # The three result pairs occur in activity, findings, development order.
    declared = list(results.values())
    if declared[::2] != declared[1::2]:
        raise ValueError("historical result pins disagree")
    return inputs, results


def _rows(runs_dir: Path, pins: _Plan, inputs: _Identities) -> list[dict[str, Any]]:
    admission = pins.copy()
    bodies = verify(runs_dir, admission, retain=True)
    if admission != pins or type(bodies) is not dict or bodies.keys() != inputs.keys():
        raise ValueError("unexpected receipt admission")
    for name, body in bodies.items():
        if type(body) is not bytes or _identity(body) != inputs[name]:
            raise ValueError("retained receipt identity differs")
    rows = build_rows(admission, bodies)
    if (
        admission != pins
        or type(rows) is not list
        or len(rows) != 6
        or any(type(row) is not dict for row in rows)
    ):
        raise ValueError("invalid operation receipt set")
    return rows


def export(runs_dir: Path, output_dir: Path) -> None:
    """Verify all 33 support files before projection and again before completion."""
    _check_destination(runs_dir, output_dir)
    pins = plan()
    inputs, results = _inventory(pins)
    rows = _rows(runs_dir, pins, inputs)
    files = {
        "receipts.csv": _encode(render_csv(rows), CSV_LIMIT),
        "index.md": _encode(render_index(rows), INDEX_LIMIT),
    }
    manifest = _json(
        {
            "schema": "p612-operation-receipts-v1",
            "inputs": inputs,
            "result_pins": results,
            "outputs": {name: _identity(raw) for name, raw in files.items()},
            "python": sys.version.split()[0],
        }
    )
    if len(manifest) > MANIFEST_LIMIT:
        raise ValueError("receipt manifest exceeds byte limit")

    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, body in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, body)

    late = verify(runs_dir, pins, retain=False)
    if type(late) is not dict or late or _inventory(pins) != (inputs, results):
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
        parser.exit(2, f"P6.12 receipt export refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
