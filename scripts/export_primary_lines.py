"""Publish P6.12a statement addresses from both historical findings pairs.

Use a physical, quiescent runs tree and a fresh disjoint output directory.
Preserve partial files after any late refusal. Only a final manifest signals
completion.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import sys
from typing import Any

from scripts.check_p63_saved_identities import _read_once
from scripts.export_development_ledger import (
    _check_destination,
    _directory,
    _identity,
    _json,
    _write,
)
from scripts.export_findings_locator import _encode
from scripts.primary_line_tables import render_csv, render_index
from src.app.historical_findings import PINS, REPORT_ID
from src.app.historical_primary_lines import ALL_PINS, build_rows

ROW_COUNT = 116
CSV_LIMIT = 96 * 1024
INDEX_LIMIT = 32 * 1024
MANIFEST_LIMIT = 16 * 1024
_JSONS = tuple(PINS)
_MARKDOWN = tuple(name.rsplit("/", 1)[0] + "/findings.md" for name in _JSONS)
_APPENDIX = (REPORT_ID["byte_count"], REPORT_ID["sha256"])
_Plan = dict[str, tuple[int, str]]


def _declarations(pins: _Plan) -> dict[str, dict[str, object]]:
    if pins.keys() != {*_JSONS, *_MARKDOWN} or any(
        pins[first] != pins[second] for first, second in (_JSONS, _MARKDOWN)
    ):
        raise ValueError("expected two complete findings pairs")
    inputs: dict[str, dict[str, object]] = {}
    for name, (size, digest) in pins.items():
        if (
            type(size) is not int
            or not 0 < size <= 9_069_422
            or type(digest) is not str
            or re.fullmatch("[0-9a-f]{64}", digest) is None
        ):
            raise ValueError("invalid historical findings identity")
        inputs[name] = {"bytes": size, "sha256": digest}
    return inputs


def _verify(runs_dir: Path, pins: _Plan, *, retain: bool) -> dict[str, bytes]:
    bodies = {}
    for name, (size, expected) in pins.items():
        digest = sha256()
        raw = bytearray()

        def consume(chunk: bytes) -> None:
            digest.update(chunk)
            if retain:
                raw.extend(chunk)

        _read_once(runs_dir / name, (size,), consume)
        if digest.hexdigest() != expected or (retain and len(raw) != size):
            raise ValueError("original findings identity differs")
        if retain:
            bodies[name] = bytes(raw)
    return bodies


def _address(report: dict[str, Any], bodies: dict[str, bytes]) -> dict[str, Any]:
    if type(report) is not dict or report.keys() != {"offset", "length", "sha256", "line"}:
        raise ValueError("invalid public appendix fields")
    start, size = report["offset"], report["length"]
    if (
        type(start) is not int
        or start < 0
        or type(size) is not int
        or size <= 0
        or type(report["line"]) is not int
        or (size, report["sha256"]) != _APPENDIX
    ):
        raise ValueError("original report identity differs")
    end = start + size
    for name in _MARKDOWN:
        raw = bodies[name]
        if (
            end > len(raw)
            or (start > 0 and raw[start - 1] != 10)
            or raw[end - 1] != 10
            or raw.count(b"\n", 0, start) + 1 != report["line"]
            or sha256(memoryview(raw)[start:end]).hexdigest() != report["sha256"]
        ):
            raise ValueError("saved report location differs")
    return dict(report)


def export(runs_dir: Path, output_dir: Path) -> None:
    """Verify all four inputs before projection and again just before completion."""
    _check_destination(runs_dir, output_dir)
    pins = ALL_PINS.copy()
    inputs = _declarations(pins)
    bodies = _verify(runs_dir, pins, retain=True)
    rows, report = build_rows(bodies)
    appendix = _address(report, bodies)
    del bodies
    if (
        type(rows) is not list
        or len(rows) != ROW_COUNT
        or any(type(row) is not dict for row in rows)
    ):
        raise ValueError("incomplete historical statements")
    files = {
        "lines.csv": _encode(render_csv(rows), CSV_LIMIT),
        "index.md": _encode(render_index(rows), INDEX_LIMIT),
    }
    manifest = _json(
        {
            "schema": "p612-primary-lines-v1",
            "inputs": inputs,
            "outputs": {name: _identity(body) for name, body in files.items()},
            "python": sys.version.split()[0],
            "appendix": appendix,
        }
    )
    if len(manifest) > MANIFEST_LIMIT:
        raise ValueError("findings manifest exceeds byte limit")

    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, body in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, body)
    _verify(runs_dir, pins, retain=False)
    if pins != ALL_PINS or not os.path.samestat(folder, _directory(output_dir)):
        raise ValueError("destination or pin set changed before completion")
    _write(output_dir / "manifest.json", manifest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        export(args.runs_dir, args.output_dir)
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(2, f"primary lines export refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
