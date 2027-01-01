"""Index the eight historical P6.9–P6.11 report publications and their receipts.

Keep the physical saved runs and disjoint export trees quiescent. Choose a
fresh output directory. Preserve partial files if a later check refuses.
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
from scripts.report_receipt_files import (
    MAX_BYTES,
    MAX_FILE_BYTES,
    MAX_RECEIPT_BYTES,
    MEMBERS,
    plan,
    verify,
)
from scripts.report_receipt_tables import render_csv, render_index
from src.app.historical_report_receipts import build_rows

ROW_COUNT = 8
CSV_LIMIT = 32 * 1024
INDEX_LIMIT = 16 * 1024
MANIFEST_LIMIT = 32 * 1024
_FAMILIES = (
    "derived-matrix",
    "derived-resources",
    "derived-retention-costs",
    "derived-confirmation-report",
)
_ROLES = ("request", "audit", "result", "markdown")
_RECEIPTS = {path for path in MEMBERS if path.endswith((".request.json", ".audit.json"))}
_Plan = dict[str, tuple[int, str]]


def _admit(pins: _Plan) -> dict[str, dict[str, object]]:
    # The register helper for small P6.3 members has a lower file ceiling.
    # Preserve the identity syntax and the dedicated report ceilings here.
    if type(pins) is not dict or len(pins) != 32 or pins.keys() != set(MEMBERS):
        raise ValueError("incomplete historical report publication plan")
    inputs: dict[str, dict[str, object]] = {}
    total = 0
    for path in MEMBERS:
        entry = pins[path]
        if type(entry) is not tuple or len(entry) != 2:
            raise ValueError("invalid historical report declaration")
        size, digest = entry
        maximum = MAX_RECEIPT_BYTES if path in _RECEIPTS else MAX_FILE_BYTES
        if (
            type(size) is not int
            or not 0 < size <= maximum
            or type(digest) is not str
            or re.fullmatch("[0-9a-f]{64}", digest) is None
        ):
            raise ValueError("invalid historical report identity")
        inputs[path] = {"bytes": size, "sha256": digest}
        total += size
    if total > MAX_BYTES:
        raise ValueError("historical reports exceed admission limit")
    return inputs


def _rows(runs_dir: Path, pins: _Plan) -> list[dict[str, Any]]:
    bodies = verify(runs_dir, pins.copy(), retain=True)
    if type(bodies) is not dict or bodies.keys() != _RECEIPTS:
        raise ValueError("expected only request and completion receipts")
    for name, raw in bodies.items():
        size, digest = pins[name]
        if type(raw) is not bytes or _identity(raw) != {"bytes": size, "sha256": digest}:
            raise ValueError("retained receipt differs from its declaration")

    rows = build_rows(pins.copy(), bodies)
    if type(rows) is not list or len(rows) != ROW_COUNT:
        raise ValueError("incomplete ordered receipt table")
    # Reconcile names in producer order. The register stores the sibling
    # paths in a different order, so its positions cannot identify attempts.
    for i, row in enumerate(rows):
        if (
            type(row) is not dict
            or row.get("family") != _FAMILIES[i // 2]
            or row.get("attempt") != ("repeat" if i % 2 else "original")
        ):
            raise ValueError("unexpected report family or publication order")
        for role, path in zip(_ROLES, MEMBERS[4 * i : 4 * i + 4], strict=True):
            size, digest = pins[path]
            if (
                type(row.get(f"{role}_bytes")) is not int
                or row[f"{role}_bytes"] != size
                or row.get(f"{role}_sha256") != digest
            ):
                raise ValueError("public row differs from admitted input")
    return rows


def export(runs_dir: Path, output_dir: Path) -> None:
    """Require a second full byte pass after the CSV and index have closed."""
    _check_destination(runs_dir, output_dir)
    pins = plan()
    inputs = _admit(pins)
    rows = _rows(runs_dir, pins)
    files = {
        "receipts.csv": _encode(render_csv(rows), CSV_LIMIT),
        "index.md": _encode(render_index(rows), INDEX_LIMIT),
    }
    manifest = _json(
        {
            "schema": "historical-report-receipts-v1",
            "inputs": inputs,
            "outputs": {name: _identity(raw) for name, raw in files.items()},
            "python": sys.version.split()[0],
        }
    )
    if len(manifest) > MANIFEST_LIMIT:
        raise ValueError("report receipts manifest exceeds byte limit")

    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, raw in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, raw)

    late = verify(runs_dir, pins.copy(), retain=False)
    if type(late) is not dict or late or inputs != _admit(pins):
        raise ValueError("completion verification differs from admission")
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
        parser.exit(2, f"report receipts export refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
