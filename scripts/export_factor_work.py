"""Publish the saved P6.3 schedule, combined and parent preflight work views.

Supply the physical runs directory and an unoccupied, disjoint destination.
Keep both trees quiescent and preserve partial outputs following a refusal.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys

from scripts.check_p63_saved_identities import (
    MEMBERS,
    Plan,
    _check_identity,
    _read_once,
    load_register,
)
from scripts.export_development_ledger import (
    _check_destination,
    _directory,
    _encode_pages,
    _identity,
    _json,
    _version,
    _write,
)
from scripts.factor_work_pages import draw_pages
from src.app.historical_factor_work import build_view

INPUT_LIMIT = 16_444_347
MAX_FILE_BYTES = 4_635_365
OUTPUT_LIMIT = 32 * 1024 * 1024
_PAGE_COUNT = 3
_FAMILIES = (
    "p63-schedule-factor-preflight",
    "p63-combined-factor-preflight",
    "p63-parent-factor-preflight",
)


def _selected_plan() -> Plan:
    # Only these fixed membership keys can become paths, never a value from a saved body.
    register = load_register()
    if tuple(register) != tuple(MEMBERS):
        raise ValueError("unexpected P6.3 register membership")
    plan = {name: register[name] for name, slot in MEMBERS.items() if slot[0] in _FAMILIES}
    if len(plan) != 18:
        raise ValueError("expected both complete triples for each preflight")
    total = 0
    for count, digest in plan.values():
        _check_identity(count, digest)
        if count > MAX_FILE_BYTES:
            raise ValueError("preflight file exceeds individual limit")
        total += count
    if total > INPUT_LIMIT:
        raise ValueError("preflight records exceed aggregate limit")
    return plan


def _read_pin(
    path: Path, count: int, expected: str, *, retain: bool, prior: bytes | None
) -> bytes:
    digest = sha256()
    raw = bytearray()
    offset = 0

    def consume(chunk: bytes) -> None:
        nonlocal offset
        digest.update(chunk)
        if prior is not None:
            if not prior.startswith(chunk, offset):
                raise ValueError("repeat bytes differ")
            offset += len(chunk)
        elif retain:
            raw.extend(chunk)

    _read_once(path, (count,), consume)
    if digest.hexdigest() != expected:
        raise ValueError("preflight whole-file SHA-256 mismatch")
    return prior if prior is not None else bytes(raw)


def _pins(runs_dir: Path, plan: Plan, *, retain: bool) -> dict[str, bytes]:
    """Read every physical file, sharing immutable storage for matching result copies."""
    admitted = {}
    shared: dict[tuple[int, str], bytes] = {}
    for name, pin in plan.items():
        path = runs_dir / name.removeprefix("artifacts/runs/")
        family, attempt, role = MEMBERS[name]
        try:
            raw = _read_pin(path, *pin, retain=retain, prior=shared.get(pin))
        except (OSError, ValueError):
            raise ValueError(f"{family} {attempt} {role}: source pin refused") from None
        if retain:
            admitted[name] = shared.setdefault(pin, raw)
    return admitted


def export(runs_dir: Path, output_dir: Path) -> None:
    """Bind all eighteen inputs on admission and again before publishing the manifest."""
    _check_destination(runs_dir, output_dir)
    plan = _selected_plan()
    inputs = {name: {"bytes": count, "sha256": digest} for name, (count, digest) in plan.items()}
    view = build_view(_pins(runs_dir, plan, retain=True), plan.copy())
    if view.get("pins") != inputs:
        raise ValueError("projected preflight source identities differ")
    numbers = _json(view)
    if len(numbers) > OUTPUT_LIMIT:
        raise ValueError("numerical preflight report exceeds export limit")

    version = _version()
    pdf, svgs = _encode_pages(draw_pages(view), page_count=_PAGE_COUNT, limit=OUTPUT_LIMIT)
    del view
    if len(svgs) != _PAGE_COUNT:
        raise ValueError("expected three historical pages")
    files = {"work.json": numbers, "work.pdf": pdf}
    for number, data in enumerate(svgs, 1):
        files[f"{number:02d}.svg"] = data
    if any(type(data) is not bytes or not data for data in files.values()):
        raise ValueError("empty or invalid historical output")
    manifest = _json(
        {
            "schema": "p63-factor-work-export-v1",
            "inputs": inputs,
            "outputs": {name: _identity(data) for name, data in files.items()},
            "page_count": _PAGE_COUNT,
            "python": sys.version.split()[0],
            "reportlab": version,
        }
    )
    if sum(map(len, files.values())) + len(manifest) > OUTPUT_LIMIT:
        raise ValueError("factor work export exceeds total byte limit")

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
        parser.exit(2, f"historical factor work export refused: {type(error).__name__}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
