"""Export byte positions in the saved P6.12 findings without decoding registered JSON.

Keep the physical runs tree and disjoint destination quiescent throughout.
Choose a fresh output directory and preserve any partial files on refusal.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from scripts.export_development_ledger import (
    _check_destination,
    _directory,
    _identity,
    _json,
    _write,
)
from scripts.findings_files import plan, verify
from scripts.findings_tables import render_csv, render_index
from src.app.findings_locator import locate

ROW_COUNT = 4_732
CSV_LIMIT = 1024**2
INDEX_LIMIT = 64 * 1024
MANIFEST_LIMIT = 32 * 1024


def _encode(text: str, limit: int) -> bytes:
    if type(text) is not str or not text.strip() or text.startswith("\ufeff") or "\r" in text:
        raise ValueError("expected nonempty text without BOM or CR")
    body = text.encode("utf-8")
    if len(body) > limit or not body.endswith(b"\n") or body.endswith(b"\n\n"):
        raise ValueError("invalid locator length or final LF")
    return body


def export(runs_dir: Path, output_dir: Path) -> None:
    """Verify every input before indexing and again after both derivative files close."""
    _check_destination(runs_dir, output_dir)
    pins = plan()
    if len(pins) != 42:
        raise ValueError("expected 38 registered identities and four Markdown copies")
    inputs = {name: {"bytes": count, "sha256": digest} for name, (count, digest) in pins.items()}
    raw = verify(runs_dir, pins.copy(), retain=True)
    if type(raw) is not bytes or not raw:
        raise ValueError("expected one verified Markdown publication")
    rows = locate(raw)
    del raw
    if type(rows) is not list or len(rows) != ROW_COUNT:
        raise ValueError("incomplete findings locator")
    files = {
        "rows.csv": _encode(render_csv(rows), CSV_LIMIT),
        "index.md": _encode(render_index(rows), INDEX_LIMIT),
    }
    manifest = _json(
        {
            "schema": "p612-findings-locator-v1",
            "inputs": inputs,
            "outputs": {name: _identity(data) for name, data in files.items()},
            "python": sys.version.split()[0],
        }
    )
    if len(manifest) > MANIFEST_LIMIT:
        raise ValueError("findings manifest exceeds byte limit")

    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, data in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, data)
    if verify(runs_dir, pins.copy(), retain=False) != b"":
        raise ValueError("completion verification retained unexpected content")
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
        parser.exit(2, f"findings locator refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
