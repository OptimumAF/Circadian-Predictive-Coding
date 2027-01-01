"""Publish the saved P6.3 development cells and the descriptive spreads in their guides.

Supply a physical runs directory and a fresh, disjoint destination. Keep both
trees and the checkout quiescent. Preserve incomplete files after any refusal.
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
    _inspect,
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
from scripts.factor_score_tables import render
from src.app.historical_factor_scores import GUIDES, build_view

_KINDS = ("schedule", "combined", "parent")
_DEVELOPMENT = {f"p63-{kind}-factor-development" for kind in _KINDS}
_PREFLIGHT = {f"p63-{kind}-factor-preflight" for kind in _KINDS}
_SCHEMA = "p63-factor-scores-v1"
_DOCS = Path(__file__).absolute().parents[1] / "docs"
GUIDE_PATHS = {kind: _DOCS / f"p63-{kind}-factor-development-results.md" for kind in _KINDS}
MAX_FILE_BYTES = 5 * 1024**2
INPUT_LIMIT = 18 * 1024**2
GUIDE_LIMIT = 128 * 1024
JSON_LIMIT = 2 * 1024**2
MARKDOWN_LIMIT = 64 * 1024
MANIFEST_LIMIT = 16 * 1024


def _plans() -> tuple[Plan, Plan]:
    """Use only fixed names. Original preflights contribute identities alone."""
    register = load_register()
    if tuple(register) != tuple(MEMBERS):
        raise ValueError("unexpected P6.3 register membership")
    plan: Plan = {}
    physical: Plan = {}
    for name, (family, attempt, _) in MEMBERS.items():
        if family in _DEVELOPMENT:
            physical[name] = plan[name] = register[name]
        elif family in _PREFLIGHT and attempt == "original":
            plan[name] = register[name]
    if len(physical) != 18 or len(plan) != 27:
        raise ValueError("incomplete development or preflight identities")
    total = 0
    for name, (count, digest) in plan.items():
        _check_identity(count, digest)
        if name in physical:
            if count > MAX_FILE_BYTES:
                raise ValueError("development file exceeds individual limit")
            total += count
    if total > INPUT_LIMIT:
        raise ValueError("development records exceed total limit")
    return plan, physical


def _bodies(runs_dir: Path, physical: Plan, *, retain: bool) -> dict[str, bytes]:
    admitted = {}
    for name, (count, expected) in physical.items():
        digest = sha256()
        raw = bytearray()

        def consume(chunk: bytes) -> None:
            digest.update(chunk)
            if retain:
                raw.extend(chunk)

        _read_once(runs_dir / name.removeprefix("artifacts/runs/"), (count,), consume)
        if digest.hexdigest() != expected:
            raise ValueError("historical development identity mismatch")
        if retain:
            admitted[name] = bytes(raw)
    return admitted


def _guides() -> dict[str, bytes]:
    """Allow complete LF or complete CRLF checkouts of each pinned text."""
    if GUIDES.keys() != set(_KINDS) or GUIDE_PATHS.keys() != set(_KINDS):
        raise ValueError("incomplete guide set")
    bodies = {}
    for kind in _KINDS:
        count, digest = GUIDES[kind]
        _check_identity(count, digest)
        path = GUIDE_PATHS[kind]
        _, info = _inspect(path)
        if not count <= info.st_size <= GUIDE_LIMIT:
            raise ValueError("guide size outside the physical limit")
        raw = bytearray()
        _read_once(path, (info.st_size,), raw.extend)
        canonical = bytes(raw).replace(b"\r\n", b"\n")
        if b"\r" in canonical or (b"\r" in raw and canonical.replace(b"\n", b"\r\n") != raw):
            raise ValueError("noncanonical guide line endings")
        if len(canonical) != count or sha256(canonical).hexdigest() != digest:
            raise ValueError("published guide identity mismatch")
        bodies[kind] = canonical
    return bodies


def export(runs_dir: Path, output_dir: Path) -> None:
    """Check all physical inputs before projection and again before publishing the manifest."""
    _check_destination(runs_dir, output_dir)
    plan, physical = _plans()
    inputs = {name: {"bytes": count, "sha256": digest} for name, (count, digest) in plan.items()}
    bodies = _bodies(runs_dir, physical, retain=True)
    guides = _guides()
    claims = {kind: _identity(raw) for kind, raw in guides.items()}
    view = build_view(bodies, plan.copy(), guides)
    del bodies, guides
    if view.keys() != {"schema_id", "families", "scope", "pins", "guides"}:
        raise ValueError("unexpected public fields")
    if view["schema_id"] != _SCHEMA or view["pins"] != inputs or view["guides"] != claims:
        raise ValueError("projected input or guide bindings differ")
    numbers = _json(view)
    if len(numbers) > JSON_LIMIT:
        raise ValueError("public scores exceed byte limit")
    text = render(view)
    if type(text) is not str or not text.strip() or text.startswith("\ufeff") or "\r" in text:
        raise ValueError("expected nonempty Markdown without BOM or CR")
    table = text.encode("utf-8")
    if not table.endswith(b"\n") or table.endswith(b"\n\n") or len(table) > MARKDOWN_LIMIT:
        raise ValueError("invalid Markdown length or terminator")
    files = {"scores.json": numbers, "spreads.md": table}
    manifest = _json(
        {
            "schema": _SCHEMA,
            "inputs": inputs,
            "guides": claims,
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
    _bodies(runs_dir, physical, retain=False)
    _guides()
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
        parser.exit(2, f"factor scores export refused: {type(error).__name__}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
