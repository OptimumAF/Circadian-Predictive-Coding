"""Export the four saved P6.7 process receipts without decoding any result body.

Supply a physical runs root and a fresh, disjoint destination. Keep both trees
quiescent throughout and preserve any incomplete files following a refusal.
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
from scripts.p67_receipt_files import FAMILIES, MEMBERS, plan, verify
from scripts.p67_receipt_table import render
from src.app.historical_p67_receipts import build_view

_SCHEMA = "p67-receipts-v1"
JSON_LIMIT = 128 * 1024
MARKDOWN_LIMIT = 16 * 1024
MANIFEST_LIMIT = 16 * 1024


def _roles() -> dict[tuple[str, str], dict[str, str]]:
    """Use public attempt order independently of the register's repeat-first order."""
    roles = {}
    for family in FAMILIES:
        stage = family.removeprefix("p67-confirmation-")
        for attempt in ("original", "repeat"):
            roles[stage, attempt] = {
                role: name
                for name, (group, run, role) in MEMBERS.items()
                if (group, run) == (family, attempt)
            }
    return roles


def export(runs_dir: Path, output_dir: Path) -> None:
    """Write the completion manifest only after all twelve physical checks pass again."""
    _check_destination(runs_dir, output_dir)
    pins = plan()
    roles = _roles()
    if type(pins) is not dict or len(pins) != 12 or pins.keys() != MEMBERS.keys():
        raise ValueError("expected the four complete confirmation triples")
    inputs = {name: {"bytes": count, "sha256": digest} for name, (count, digest) in pins.items()}
    bodies = verify(runs_dir, pins.copy(), retain=True)
    small = {name for name, (_, _, role) in MEMBERS.items() if role != "result"}
    if type(bodies) is not dict or bodies.keys() != small:
        raise ValueError("expected only the four requests and four audits")
    if any(type(body) is not dict for body in bodies.values()):
        raise ValueError("expected decoded receipt objects")
    view = build_view(bodies, pins.copy())
    del bodies
    if type(view) is not dict or view.keys() != {"schema_id", "rows"}:
        raise ValueError("unexpected public receipt fields")
    if view["schema_id"] != _SCHEMA:
        raise ValueError("unexpected receipt schema")
    rows = view["rows"]
    if type(rows) is not list or len(rows) != len(roles):
        raise ValueError("expected four ordered receipts")
    for row, ((stage, attempt), paths) in zip(rows, roles.items(), strict=True):
        if type(row) is not dict or row.get("stage") != stage or row.get("attempt") != attempt:
            raise ValueError("unexpected receipt order")
        for role, path in paths.items():
            if row.get(f"{role}_sha256") != pins[path][1]:
                raise ValueError("projected receipt differs from its source identity")

    numbers = _json(view)
    if len(numbers) > JSON_LIMIT:
        raise ValueError("receipt JSON exceeds byte limit")
    text = render(view)
    if type(text) is not str or not text.strip() or text.startswith("\ufeff") or "\r" in text:
        raise ValueError("expected nonempty Markdown without BOM or CR")
    table = text.encode("utf-8")
    if len(table) > MARKDOWN_LIMIT or not table.endswith(b"\n") or table.endswith(b"\n\n"):
        raise ValueError("invalid Markdown length or terminator")
    files = {"receipts.json": numbers, "receipts.md": table}
    manifest = _json(
        {
            "schema": _SCHEMA,
            "inputs": inputs,
            "outputs": {name: _identity(data) for name, data in files.items()},
            "python": sys.version.split()[0],
        }
    )
    if len(manifest) > MANIFEST_LIMIT:
        raise ValueError("receipt manifest exceeds byte limit")

    _check_destination(runs_dir, output_dir)
    output_dir.mkdir()
    folder = _directory(output_dir)
    for name, data in files.items():
        if not os.path.samestat(folder, _directory(output_dir)):
            raise ValueError("destination changed during export")
        _write(output_dir / name, data)
    remaining = verify(runs_dir, pins.copy(), retain=False)
    if type(remaining) is not dict or remaining:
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
        parser.exit(2, f"confirmation receipts refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
