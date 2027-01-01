"""Export the original P6.3 gating and replay pilot pairs in their saved order.

Supply the physical runs directory and a fresh destination outside it.
Keep both trees quiescent and preserve partial files if a check fails.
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
    _identity,
    _json,
    _write,
)
from scripts.pilot_tables import render
from src.app.historical_pilot_pairs import build_view

_FAMILIES = ("p63-gating-pilot", "p63-replay-factor-pilot")
_SCHEMA = "p63-pilot-pairs-v1"
MAX_FILE_BYTES = 128 * 1024
INPUT_LIMIT = 256 * 1024
OUTPUT_LIMIT = 128 * 1024
MANIFEST_LIMIT = 8 * 1024


def _selected_plan() -> Plan:
    """Choose only the two complete pairs from the frozen publication register."""
    register = load_register()
    if tuple(register) != tuple(MEMBERS):
        raise ValueError("unexpected publication register membership")
    plan = {name: register[name] for name, slot in MEMBERS.items() if slot[0] in _FAMILIES}
    if len(plan) != 12:
        raise ValueError("expected original and repeat triples for both pilots")
    total = 0
    for count, digest in plan.values():
        _check_identity(count, digest)
        if count > MAX_FILE_BYTES:
            raise ValueError("pilot input exceeds file limit")
        total += count
    if total > INPUT_LIMIT:
        raise ValueError("pilot inputs exceed aggregate limit")
    return plan


def _pins(runs_dir: Path, plan: Plan, *, retain: bool) -> dict[str, bytes]:
    """Verify all twelve physical files before passing any body to the projector."""
    admitted: dict[str, bytes] = {}
    for name, (count, expected) in plan.items():
        digest = sha256()
        raw = bytearray()
        seen = 0

        def consume(chunk: bytes) -> None:
            nonlocal seen
            digest.update(chunk)
            seen += len(chunk)
            if retain:
                raw.extend(chunk)

        _read_once(runs_dir / name.removeprefix("artifacts/runs/"), (count,), consume)
        if seen != count or digest.hexdigest() != expected:
            raise ValueError("historical pilot identity mismatch")
        if retain:
            admitted[name] = bytes(raw)
    return admitted


def export(runs_dir: Path, output_dir: Path) -> None:
    """Write the manifest only after both derivatives close and all inputs pass again."""
    _check_destination(runs_dir, output_dir)
    plan = _selected_plan()
    inputs = {name: {"bytes": count, "sha256": digest} for name, (count, digest) in plan.items()}
    view = build_view(_pins(runs_dir, plan, retain=True), plan.copy())
    if view.keys() != {"schema_id", "families", "scope", "pins"} or view["schema_id"] != _SCHEMA:
        raise ValueError("unexpected public pilot schema")
    if view["pins"] != inputs:
        raise ValueError("projected pilot identities differ")
    numbers = _json(view)
    if not numbers or len(numbers) > OUTPUT_LIMIT:
        raise ValueError("invalid pilot JSON length")
    text = render(view)
    if type(text) is not str or not text.strip() or text.startswith("\ufeff") or "\r" in text:
        raise ValueError("expected nonempty pilot text without BOM or CR")
    table = text.encode("utf-8")
    if not table.endswith(b"\n") or table.endswith(b"\n\n") or len(table) > OUTPUT_LIMIT:
        raise ValueError("invalid pilot Markdown length or terminator")

    files = {"pilots.json": numbers, "pilots.md": table}
    manifest = _json(
        {
            "schema": _SCHEMA,
            "inputs": inputs,
            "outputs": {name: _identity(data) for name, data in files.items()},
            "python": sys.version.split()[0],
        }
    )
    if len(manifest) > MANIFEST_LIMIT:
        raise ValueError("pilot manifest exceeds byte limit")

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        export(args.runs_dir, args.output_dir)
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(2, f"pilot pairs export refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
