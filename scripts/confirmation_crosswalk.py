"""Print the saved P6.12a decisions and contrasts from a quiescent physical runs tree."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import re
import sys

from scripts.check_p63_saved_identities import Plan, _read_once
from scripts.confirmation_table import render
from scripts.export_development_ledger import _directory
from src.app.historical_findings import PINS, build_view

_ORIGINAL = "p612-confirmation-findings-pure/findings.result.json"
_REPEAT = "p612-confirmation-findings-repeat-pure/findings.result.json"


def _plan() -> Plan:
    plan = PINS.copy()
    if plan.keys() != {_ORIGINAL, _REPEAT} or plan[_ORIGINAL] != plan[_REPEAT]:
        raise ValueError("expected the matching confirmation pair")
    for count, digest in plan.values():
        if type(count) is not int or not 0 < count <= 9_069_422:
            raise ValueError("unexpected findings length")
        if type(digest) is not str or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("invalid findings SHA-256")
    return plan


def _read_pair(runs_dir: Path, plan: Plan, *, retain: bool) -> dict[str, bytes]:
    """Check each file independently and share immutable storage for identical copies."""
    raw = bytearray()
    for name in (_ORIGINAL, _REPEAT):
        count, expected = plan[name]
        digest = sha256()
        offset = 0

        def consume(chunk: bytes) -> None:
            nonlocal offset
            digest.update(chunk)
            if retain:
                if name == _ORIGINAL:
                    raw.extend(chunk)
                elif not raw.startswith(chunk, offset):
                    raise ValueError("repeat differs from original")
            offset += len(chunk)

        _read_once(runs_dir / name, (count,), consume)
        if offset != count or digest.hexdigest() != expected:
            raise ValueError("historical findings pin mismatch")
    return dict.fromkeys(plan, bytes(raw)) if retain else {}


def export(runs_dir: Path) -> str:
    """Admit the complete pair before decoding and recheck it before releasing any text."""
    _directory(runs_dir)
    plan = _plan()
    view = build_view(_read_pair(runs_dir, plan, retain=True))
    table = render(view)
    _read_pair(runs_dir, plan, retain=False)
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--runs-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        table = export(args.runs_dir)
    except (OSError, ValueError, RecursionError) as error:
        parser.exit(2, f"confirmation crosswalk refused: {type(error).__name__}\n")
    sys.stdout.write(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
