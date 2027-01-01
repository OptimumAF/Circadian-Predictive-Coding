"""Export P6.12 development setting and role addresses to a fresh directory.

Both retained ledgers must match at admission and before completion. Keep
both trees quiescent and preserve partial outputs if publication stops.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import sys

from scripts.confirmation_cost_index import _encode
from scripts.development_role_tables import render_csv, render_index
from scripts.export_development_ledger import (
    _ACCEPTED,
    _FILENAMES,
    PINS,
    _check_destination,
    _decode,
    _directory,
    _identity,
    _json,
    _pins,
    _write,
)
from src.app.historical_development_roles import build_rows

ROW_COUNT = 168
CSV_LIMIT = 128 * 1024
INDEX_LIMIT = 16 * 1024
MANIFEST_LIMIT = 16 * 1024


def _check_identity(count: int, digest: str) -> None:
    """Apply the development ledger ceiling, including both full-size records."""
    if (
        type(count) is not int
        or not 0 < count <= _ACCEPTED[0]
        or type(digest) is not str
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
    ):
        raise ValueError("invalid development ledger identity")


def export(runs_dir: Path, output_dir: Path) -> None:
    """Bind the complete original and repeat, then publish only public addresses."""
    _check_destination(runs_dir, output_dir)
    pins = PINS.copy()
    if tuple(pins) != _FILENAMES or len(set(pins.values())) != 1:
        raise ValueError("expected two matching development records")
    inputs = {}
    for name, (count, digest) in pins.items():
        _check_identity(count, digest)
        inputs[name] = {"bytes": count, "sha256": digest}

    raw = _pins(runs_dir, retain=True)
    # _decode consumes this buffer. Check its identity before transferring
    # ownership and keep private records out of both renderers and the manifest.
    if type(raw) is not bytearray or (len(raw), sha256(raw).hexdigest()) != pins[_FILENAMES[0]]:
        raise ValueError("retained development bytes differ")
    rows = build_rows(_decode(raw))
    if (
        type(rows) is not list
        or len(rows) != ROW_COUNT
        or any(type(row) is not dict for row in rows)
    ):
        raise ValueError("incomplete development projection")
    files = {
        "roles.csv": _encode(render_csv(rows), CSV_LIMIT),
        "index.md": _encode(render_index(rows), INDEX_LIMIT),
    }
    manifest = _json(
        {
            "schema": "p612-development-roles-v1",
            "inputs": inputs,
            "outputs": {name: _identity(body) for name, body in files.items()},
            "python": sys.version.split()[0],
        }
    )
    if len(manifest) > MANIFEST_LIMIT:
        raise ValueError("development roles manifest exceeds byte limit")

    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, body in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, body)

    late = _pins(runs_dir, retain=False)
    if type(late) is not bytearray or late or pins != PINS:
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
        parser.exit(2, f"development roles export refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
