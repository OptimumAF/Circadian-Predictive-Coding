"""Write an ordered index of registered derived paths without decoding their saved bodies.

Supply the physical runs root and a fresh destination outside it. Keep both
trees quiescent and preserve any incomplete files following a refusal.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import os
from pathlib import Path
import sys

from scripts.derived_report_files import Plan, plan, verify
from scripts.derived_report_tables import render_csv, render_index
from scripts.export_development_ledger import (
    _check_destination,
    _directory,
    _identity,
    _json,
    _write,
)
from src.app.historical_derived_reports import project

CSV_LIMIT = 128 * 1024
INDEX_LIMIT = 32 * 1024
MANIFEST_LIMIT = 64 * 1024
_FIELDS = {
    "path",
    "bytes",
    "sha256",
    "family",
    "origin_kind",
    "role",
    "publication",
    "primary",
    "matching_paths",
}


def _encode(text: str, limit: int) -> bytes:
    if type(text) is not str or not text.strip() or text.startswith("\ufeff") or "\r" in text:
        raise ValueError("expected nonempty text without BOM or CR")
    data = text.encode("utf-8")
    if len(data) > limit or not data.endswith(b"\n") or data.endswith(b"\n\n"):
        raise ValueError("invalid report length or terminator")
    return data


def _check_sources(check: Callable[[Path, Plan], object], root: Path, pins: Plan) -> None:
    """The stream check may signal refusal but must never supply saved content."""
    if check(root, pins.copy()) is not None:
        raise ValueError("unexpected source content")


def export(runs_dir: Path, output_dir: Path) -> None:
    """Bind each displayed identity and withhold the manifest until both passes finish."""
    _check_destination(runs_dir, output_dir)
    pins = plan()
    if type(pins) is not dict or len(pins) != 190:
        raise ValueError("expected 190 registered paths")
    inputs = {name: {"bytes": pin[0], "sha256": pin[1]} for name, pin in pins.items()}
    _check_sources(verify, runs_dir, pins)
    rows = project(pins.copy())
    if type(rows) is not list or len(rows) != len(pins):
        raise ValueError("incomplete derived report index")
    for row, (name, pin) in zip(rows, pins.items(), strict=True):
        if type(row) is not dict or row.keys() != _FIELDS:
            raise ValueError("unexpected public report fields")
        if row["path"] != name or type(row["bytes"]) is not int:
            raise ValueError("incorrect register order or size type")
        identity = row["bytes"], row["sha256"], row["family"], row["origin_kind"]
        if identity != pin:
            raise ValueError("displayed identity differs from register")

    files = {
        "paths.csv": _encode(render_csv(rows), CSV_LIMIT),
        "index.md": _encode(render_index(rows), INDEX_LIMIT),
    }
    manifest = _json(
        {
            "schema": "derived-reports-v1",
            "inputs": inputs,
            "outputs": {name: _identity(data) for name, data in files.items()},
            "python": sys.version.split()[0],
        }
    )
    if len(manifest) > MANIFEST_LIMIT:
        raise ValueError("manifest exceeds byte limit")

    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, data in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, data)
    _check_sources(verify, runs_dir, pins)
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
        parser.exit(2, f"derived reports export refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
