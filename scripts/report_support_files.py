"""Open only the 108 support paths admitted for the derived-report link index."""

from __future__ import annotations

import hashlib
from pathlib import Path

from scripts import derived_report_files
from scripts.check_p63_saved_identities import VerificationError, _read_once, _require
from scripts.derived_report_files import Plan

# Inclusive paths.csv intervals in docs/derived-reports.md order. The five
# timeout rows (9, 24..27) stay out even where a result digest repeats.
POSITIONS = tuple(
    index
    for first, last in (
        (0, 4),
        (7, 8),
        (10, 12),
        (16, 19),
        (23, 23),
        (28, 30),
        (34, 35),
        (39, 41),
        (45, 46),
        (50, 52),
        (55, 56),
        (60, 61),
        (104, 142),
        (145, 148),
        (151, 181),
        (185, 186),
    )
    for index in range(first, last + 1)
)
MAX_BYTES = 3_853_934
MAX_FILE_BYTES = 1_608_771
# Ordered 190 register names with artifacts/runs/ and one LF each. Counts and
# sorting alone cannot detect path substitution between admission and a pass.
ROSTER_SHA256 = "781f571ebefbd76f161afa09d84d0cb091b80f0a254b0a29d7e7515b537cf6e6"


def _selected(pins: Plan) -> list[tuple[int, str, int, str]]:
    derived_report_files._check_plan(pins)
    roster = ("\n".join(pins) + "\n").encode("ascii")
    _require(hashlib.sha256(roster).hexdigest() == ROSTER_SHA256, "support roster differs")
    names = tuple(pins)
    selected = []
    total = 0
    for index in POSITIONS:
        name = names[index]
        size, digest, _, _ = pins[name]
        _require(
            size <= MAX_FILE_BYTES and name.endswith(".jsonl") == (index in (12, 16, 19, 23)),
            "support record size or format differs",
        )
        selected.append((index, name.removeprefix("artifacts/runs/"), size, digest))
        total += size
    _require(len(selected) == 108 and total == MAX_BYTES, "support scope differs")
    return selected


def plan() -> Plan:
    """Keep all registered identities as candidate links, including unopened positions."""
    pins = derived_report_files.plan()
    _selected(pins)
    return pins


def _read_record(path: Path, size: int, expected: str, retain: bool) -> bytes:
    digest = hashlib.sha256()
    body = bytearray()
    consumed = 0

    def consume(chunk: bytes) -> None:
        nonlocal consumed
        _require(0 < len(chunk) <= min(size - consumed, 64 * 1024), "invalid support block")
        digest.update(chunk)
        consumed += len(chunk)
        if retain:
            body.extend(chunk)

    _read_once(path, (size,), consume)
    _require(consumed == size and digest.hexdigest() == expected, "support identity differs")
    return bytes(body)


def verify(runs_dir: Path, pins: Plan, *, retain: bool) -> dict[int, bytes]:
    """Complete one bounded pass. Return ordinal bodies only when requested."""
    _require(type(retain) is bool, "expected an exact support retention flag")
    bodies: dict[int, bytes] = {}
    try:
        for index, relative, size, expected in _selected(pins):
            body = _read_record(runs_dir / relative, size, expected, retain)
            if retain:
                bodies[index] = body
    except (OSError, ValueError):
        raise VerificationError("support byte verification refused") from None
    return bodies
