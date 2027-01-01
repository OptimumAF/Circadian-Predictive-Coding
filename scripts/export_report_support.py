"""Index exact P6.9–P6.12 support links without opening any primary result.

Use disjoint, quiescent physical trees. Preserve incomplete output on refusal.
The last manifest covers only admitted support files and the two public tables.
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
from scripts.report_support_files import MAX_BYTES, MAX_FILE_BYTES, POSITIONS, plan, verify
from scripts.report_support_tables import render_csv, render_index
from src.app.historical_report_support import build_rows

CSV_LIMIT = 256 * 1024
INDEX_LIMIT = 16 * 1024
MANIFEST_LIMIT = 64 * 1024
_Plan = dict[str, tuple[int, str, str, str]]
_Inputs = dict[str, dict[str, object]]
_NAME = re.compile(r"artifacts/runs/(?:[A-Za-z0-9_-]+/)*(?:[A-Za-z0-9_-]+\.)+jsonl?")


def _inventory(pins: _Plan) -> _Inputs:
    # The complete register supplies candidate references. Only the approved
    # positions may supply body bytes or appear as manifest inputs.
    if type(pins) is not dict or len(pins) != 190:
        raise ValueError("expected complete support register")
    inputs: _Inputs = {}
    total = 0
    previous = ""
    for position, (name, pin) in enumerate(pins.items()):
        if (
            type(name) is not str
            or name <= previous
            or _NAME.fullmatch(name) is None
            or type(pin) is not tuple
            or len(pin) != 4
        ):
            raise ValueError("invalid support register entry")
        previous = name
        size, digest, family, role = pin
        if (
            type(size) is not int
            or size <= 0
            or type(digest) is not str
            or re.fullmatch("[0-9a-f]{64}", digest) is None
            or type(family) is not str
            or not family
            or type(role) is not str
            or not role
        ):
            raise ValueError("invalid publication identity")
        if position in POSITIONS:
            if size > MAX_FILE_BYTES:
                raise ValueError("oversized support file")
            inputs[name] = {"bytes": size, "sha256": digest}
            total += size
    if len(inputs) != 108 or total > MAX_BYTES:
        raise ValueError("unexpected support scope or budget")
    return inputs


def _rows(runs_dir: Path, pins: _Plan, inputs: _Inputs) -> list[dict[str, Any]]:
    admission = pins.copy()
    bodies = verify(runs_dir, admission, retain=True)
    if (
        tuple(admission.items()) != tuple(pins.items())
        or type(bodies) is not dict
        or any(type(key) is not int for key in bodies)
        or bodies.keys() != set(POSITIONS)
    ):
        raise ValueError("unexpected support admission")
    for position, name in zip(POSITIONS, inputs, strict=True):
        raw = bodies[position]
        if type(raw) is not bytes or _identity(raw) != inputs[name]:
            raise ValueError("retained support bytes differ")

    rows = build_rows(admission, bodies)
    if (
        tuple(admission.items()) != tuple(pins.items())
        or type(rows) is not list
        or len(rows) != 108
    ):
        raise ValueError("unexpected support projection")
    fields = {"source_row", "family", "source_sha256", "documents", "targets"}
    for row, position, name in zip(rows, POSITIONS, inputs, strict=True):
        if (
            type(row) is not dict
            or row.keys() != fields
            or type(row["source_row"]) is not int
            or row["source_row"] != position
            or row["family"] != pins[name][2]
            or row["source_sha256"] != pins[name][1]
        ):
            raise ValueError("public support identity differs")
    return rows


def export(runs_dir: Path, output_dir: Path) -> None:
    """Admit support bytes twice with projection and exclusive writes in between."""
    _check_destination(runs_dir, output_dir)
    pins = plan()
    inputs = _inventory(pins)
    rows = _rows(runs_dir, pins, inputs)
    files = {
        "links.csv": _encode(render_csv(rows), CSV_LIMIT),
        "index.md": _encode(render_index(rows), INDEX_LIMIT),
    }
    manifest = _json(
        {
            "schema": "report-support-links-v1",
            "python": sys.version.split()[0],
            "inputs": inputs,
            "outputs": {name: _identity(body) for name, body in files.items()},
        }
    )
    if len(manifest) > MANIFEST_LIMIT:
        raise ValueError("support manifest exceeds byte limit")

    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, body in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, body)

    completion = pins.copy()
    late = verify(runs_dir, completion, retain=False)
    if type(late) is not dict or late or tuple(completion.items()) != tuple(pins.items()):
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
        parser.exit(2, f"report support export refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
