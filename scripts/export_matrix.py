"""Export the historical P6.9a confirmation matrix from its pinned original and repeat.

Keep the two trees disjoint and quiescent. Use a fresh output directory and
preserve any partial files if the export stops before the completion manifest.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys

from scripts.check_p63_saved_identities import Plan, _check_identity, _read_once
from scripts.export_development_ledger import (
    _check_destination,
    _directory,
    _encode_pages,
    _identity,
    _json,
    _version,
    _write,
)
from scripts.matrix_pages import draw_pages
from src.app.historical_matrix import PINS, build_view

_FILENAMES = (
    "p69-confirmation-matrix/confirmation-matrix.result.json",
    "p69-confirmation-matrix-repeat/confirmation-matrix.result.json",
)
_PAGE_COUNT = 16
OUTPUT_LIMIT = 32 * 1024**2


def _plan() -> Plan:
    plan = PINS.copy()
    original, repeat = _FILENAMES
    if set(plan) != set(_FILENAMES) or plan[original] != plan[repeat]:
        raise ValueError("expected the matching original and repeat pins")
    for count, digest in plan.values():
        _check_identity(count, digest)
        if count > 1_973_394:
            raise ValueError("historical matrix exceeds the per-file limit")
    return plan


def _read_pair(runs_dir: Path, plan: Plan, *, retain: bool) -> dict[str, bytes]:
    bodies: dict[str, bytes] = {}
    for name in _FILENAMES:
        count, expected = plan[name]
        digest = sha256()
        body = bytearray()

        def consume(chunk: bytes) -> None:
            digest.update(chunk)
            if retain:
                body.extend(chunk)

        _read_once(runs_dir / name, (count,), consume)
        if digest.hexdigest() != expected:
            raise ValueError(f"historical matrix pin mismatch for {name}")
        if retain:
            if name == _FILENAMES[0]:
                bodies[name] = bytes(body)
            else:
                if body != bodies[_FILENAMES[0]]:
                    raise ValueError("historical matrix repeat differs from original")
                bodies[name] = bodies[_FILENAMES[0]]
    return bodies


def export(runs_dir: Path, output_dir: Path) -> None:
    """Admit both inputs before projection and check both again after all pages close."""
    _check_destination(runs_dir, output_dir)
    plan = _plan()
    inputs = {name: {"bytes": count, "sha256": digest} for name, (count, digest) in plan.items()}
    view = build_view(_read_pair(runs_dir, plan, retain=True))
    if view.get("pins") != inputs:
        raise ValueError("matrix source identities differ from the admitted pair")
    numbers = _json(view)
    if len(numbers) > OUTPUT_LIMIT:
        raise ValueError("numerical matrix exceeds export limit")

    version = _version()
    pdf, svgs = _encode_pages(draw_pages(view), page_count=_PAGE_COUNT, limit=OUTPUT_LIMIT)
    if len(svgs) != _PAGE_COUNT:
        raise ValueError("expected sixteen matrix SVG outputs")
    files = {"matrix.json": numbers, "matrix.pdf": pdf}
    for number, data in enumerate(svgs, 1):
        files[f"{number:02d}.svg"] = data
    if any(type(data) is not bytes or not data for data in files.values()):
        raise ValueError("empty or invalid matrix output")
    manifest = _json(
        {
            "schema": "p69-matrix-export-v1",
            "inputs": inputs,
            "outputs": {name: _identity(data) for name, data in files.items()},
            "page_count": _PAGE_COUNT,
            "python": sys.version.split()[0],
            "reportlab": version,
        }
    )
    if sum(map(len, files.values())) + len(manifest) > OUTPUT_LIMIT:
        raise ValueError("matrix export exceeds total byte limit")

    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, data in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, data)
    _read_pair(runs_dir, plan, retain=False)
    if not os.path.samestat(folder, _directory(output_dir)):
        raise ValueError("destination changed before manifest")
    _write(output_dir / "manifest.json", manifest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        export(args.runs_dir, args.output_dir)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(2, f"matrix export refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
