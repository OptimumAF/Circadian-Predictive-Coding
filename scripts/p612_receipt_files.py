"""Admit three P6.12 publication families and open only their registered support records."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re

from scripts import derived_report_files
from scripts.check_p63_saved_identities import VerificationError, _read_once, _require

Plan = dict[str, tuple[int, str]]
MAX_BYTES = 659_236

# Register rows 65–103 in docs/derived-reports.md include the preserved
# failures and first development source snapshot. Never select by digest or glob.
SIZES = {
    "p612-confirmation-activity-actual-validation.json": 4_790,
    "p612-confirmation-activity-handoff-validation.json": 36_138,
    "p612-confirmation-activity-new-checks.json": 1_160,
    "p612-confirmation-activity-original-b2a-acceptance-audit.json": 41_662,
    "p612-confirmation-activity-related-checks.json": 1_497,
    "p612-confirmation-activity-repeat.operation.json": 4_285,
    "p612-confirmation-activity-repeat.result.json": 36_742_525,
    "p612-confirmation-activity-source-dependency-failure.json": 640,
    "p612-confirmation-activity-source-preflight-failure.json": 768,
    "p612-confirmation-activity-source.json": 41_525,
    "p612-confirmation-activity-static-checks.json": 3_120,
    "p612-confirmation-activity.operation.json": 4_277,
    "p612-confirmation-activity.result.json": 36_742_525,
    "p612-confirmation-findings-acceptance-audit.json": 42_744,
    "p612-confirmation-findings-handoff-validation.json": 31_530,
    "p612-confirmation-findings-new-checks.json": 1_382,
    "p612-confirmation-findings-pure/findings.result.json": 9_069_422,
    "p612-confirmation-findings-pure/operation.json": 3_059,
    "p612-confirmation-findings-related-checks.json": 2_059,
    "p612-confirmation-findings-repeat-pure/findings.result.json": 9_069_422,
    "p612-confirmation-findings-repeat-pure/operation.json": 3_059,
    "p612-confirmation-findings-source.json": 36_756,
    "p612-confirmation-findings-static-checks.json": 3_141,
    "p612-confirmation-findings-validation.json": 11_566,
    "p612-development-findings-actual-validation.json": 3_806,
    "p612-development-findings-attempt-v1-source/src/config/p612_development_inputs.json": 5_714,
    "p612-development-findings-handoff-validation.json": 49_827,
    "p612-development-findings-new-checks-v2.json": 1_276,
    "p612-development-findings-new-checks.json": 2_770,
    "p612-development-findings-original-b1-acceptance-audit.json": 118_250,
    "p612-development-findings-related-checks-v2.json": 2_699,
    "p612-development-findings-repeat.operation.json": 39_577,
    "p612-development-findings-repeat.result.json": 43_831_409,
    "p612-development-findings-source-v2.json": 58_368,
    "p612-development-findings-source.json": 54_911,
    "p612-development-findings-static-checks-v2.json": 3_355,
    "p612-development-findings-static-checks.json": 3_956,
    "p612-development-findings.operation.json": 39_569,
    "p612-development-findings.result.json": 43_831_409,
}
MEMBERS = tuple(SIZES)
RETAINED = tuple(name for name in MEMBERS if not name.endswith(".result.json"))
_FAMILIES = ("confirmation-activity", "confirmation-findings", "development-findings")


def _check_plan(pins: Plan) -> None:
    _require(type(pins) is dict and tuple(pins) == MEMBERS, "P6.12 member paths differ")
    for name, pin in pins.items():
        _require(
            type(name) is str
            and type(pin) is tuple
            and len(pin) == 2
            and type(pin[0]) is int
            and 0 < pin[0] == SIZES[name]
            and type(pin[1]) is str
            and re.fullmatch("[0-9a-f]{64}", pin[1]) is not None,
            "invalid P6.12 member pin",
        )
    _require(sum(pins[name][0] for name in RETAINED) == MAX_BYTES, "support byte count differs")
    for family in _FAMILIES:
        primary, repeat = (
            pins[name]
            for name in MEMBERS
            if name.startswith("p612-" + family) and name not in RETAINED
        )
        _require(primary == repeat, "paired P6.12 output pins differ")


def plan() -> Plan:
    """Bind each support file and both unopened primary pins to its historical family."""
    register = derived_report_files.plan()
    pins: Plan = {}
    for name in MEMBERS:
        family = next(item for item in _FAMILIES if name.startswith("p612-" + item))
        role = (
            "saved_audit_with_possible_upstream_assertions"
            if name.endswith("-acceptance-audit.json")
            else "saved_result_or_observation"
        )
        entry = register.get("artifacts/runs/" + name)
        if type(entry) is not tuple or len(entry) != 4 or entry[2:] != ("derived-" + family, role):
            raise VerificationError("P6.12 registration differs")
        pins[name] = entry[0], entry[1]
    _check_plan(pins)
    return pins


def _read_record(path: Path, size: int, expected: str, retain: bool) -> bytes:
    digest = hashlib.sha256()
    body = bytearray()
    consumed = 0

    def consume(chunk: bytes) -> None:
        nonlocal consumed
        _require(0 < len(chunk) <= min(size - consumed, 64 * 1024), "invalid receipt block")
        digest.update(chunk)
        consumed += len(chunk)
        if retain:
            body.extend(chunk)

    _read_once(path, (size,), consume)
    _require(consumed == size and digest.hexdigest() == expected, "receipt identity differs")
    return bytes(body)


def verify(runs_dir: Path, pins: Plan, *, retain: bool) -> dict[str, bytes]:
    """Check all declarations before streaming the 33 support paths only."""
    _check_plan(pins)
    bodies: dict[str, bytes] = {}
    try:
        for name in RETAINED:
            size, expected = pins[name]
            body = _read_record(runs_dir / name, size, expected, retain)
            if retain:
                bodies[name] = body
    except (OSError, ValueError):
        raise VerificationError("P6.12 support verification refused") from None
    return bodies
