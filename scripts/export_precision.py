"""Display saved P6.7 pilot variability and precision feasibility side by side.

Use a quiescent physical runs directory and an unoccupied, disjoint destination.
Keep partial files on refusal. A historical display grants no new study authority.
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
from scripts.precision_pages import draw_pages
from src.app.historical_precision import PINS, build_view

OUTPUT_LIMIT = 32 * 1024 * 1024
_PAGE_COUNT = 6
_PAIRS = (
    ("p67-pilot-variability.result.json", "p67-pilot-variability-repeat.result.json"),
    ("p67-precision-feasibility.result.json", "p67-precision-feasibility-repeat.result.json"),
)


def _plan() -> Plan:
    if set(PINS) != {name for pair in _PAIRS for name in pair}:
        raise ValueError("expected both original and repeat files for both historical reports")
    plan = PINS.copy()
    for original, repeat in _PAIRS:
        if plan[original] != plan[repeat]:
            raise ValueError("expected both copies to share the original identity")
    for size, digest in plan.values():
        _check_identity(size, digest)
        if size > 319_140:
            raise ValueError("historical precision file exceeds the individual limit")
    if sum(count for count, _ in plan.values()) > 1_272_626:
        raise ValueError("historical precision files exceed the combined limit")
    return plan


def _pins(runs_dir: Path, plan: Plan, *, retain: bool) -> dict[str, bytes]:
    """Verify all four physical copies even when retaining only the two distinct bodies."""
    bodies: dict[str, bytes] = {}
    for original, repeat in _PAIRS:
        for name in (original, repeat):
            count, expected = plan[name]
            digest = sha256()
            raw = bytearray()

            def consume(chunk: bytes) -> None:
                digest.update(chunk)
                if retain:
                    raw.extend(chunk)

            try:
                _read_once(runs_dir / name, (count,), consume)
            except (ValueError, OSError):
                raise ValueError(f"physical read refused for {name}") from None
            if digest.hexdigest() != expected:
                raise ValueError(f"whole-file SHA-256 differs for {name}")
            if retain:
                if name == original:
                    bodies[name] = bytes(raw)
                elif raw != bodies[original]:
                    raise ValueError("historical repeat bytes differ")
                else:
                    bodies[name] = bodies[original]
    return bodies


def export(runs_dir: Path, output_dir: Path) -> None:
    """Bind both complete pairs before decoding and before the final receipt."""
    _check_destination(runs_dir, output_dir)
    plan = _plan()
    inputs = {name: {"bytes": count, "sha256": digest} for name, (count, digest) in plan.items()}
    view = build_view(_pins(runs_dir, plan, retain=True))
    if view.get("pins") != inputs:
        raise ValueError("projected precision identities differ from the accepted report pairs")
    numbers = _json(view)
    if len(numbers) > OUTPUT_LIMIT:
        raise ValueError("numerical precision report exceeds export limit")

    version = _version()
    pdf, svgs = _encode_pages(draw_pages(view), page_count=_PAGE_COUNT, limit=OUTPUT_LIMIT)
    if len(svgs) != _PAGE_COUNT:
        raise ValueError("expected six precision pages")
    files = {"precision.json": numbers, "precision.pdf": pdf}
    for index, data in enumerate(svgs, 1):
        files[f"{index:02d}.svg"] = data
    if any(type(data) is not bytes or not data for data in files.values()):
        raise ValueError("empty or invalid historical document")
    manifest = _json(
        {
            "schema": "p67-precision-export-v1",
            "inputs": inputs,
            "outputs": {name: _identity(data) for name, data in files.items()},
            "page_count": _PAGE_COUNT,
            "python": sys.version.split()[0],
            "reportlab": version,
        }
    )
    if sum(map(len, files.values())) + len(manifest) > OUTPUT_LIMIT:
        raise ValueError("precision export exceeds total byte limit")

    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, data in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, data)
    _pins(runs_dir, plan, retain=False)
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
        parser.exit(2, f"historical precision export refused: {type(error).__name__}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
