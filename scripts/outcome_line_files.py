"""Verify the accepted pure and v2 outcome publications without opening failed attempts."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
import re

from scripts import derived_report_files
from scripts.check_p63_saved_identities import VerificationError, _read_once, _require

Plan = dict[str, tuple[int, str]]
MAX_BYTES = 160 * 1024 * 1024
MAX_FILE_BYTES = 40 * 1024 * 1024

_PURE = "p610-outcome-cost-pure"
_V2 = "p610-outcome-costs-v2"
_OUTPUTS = ("outcome-costs.result.json", "outcome-costs.md")
_RECEIPTS = ("outcome-costs.request.json", "outcome-costs.audit.json")
_ROLES = {
    "outcome-costs.result.json": "saved_result_or_observation",
    "outcome-costs.request.json": "saved_request_declaration",
    "outcome-costs.audit.json": "saved_audit_with_possible_upstream_assertions",
}
MEMBERS = tuple(
    f"{directory}{repeat}/{leaf}"
    for directory in (_PURE, _V2)
    for repeat in ("", "-repeat")
    for leaf in (_OUTPUTS if directory == _PURE else _RECEIPTS + _OUTPUTS)
)
RETAINED = tuple(name for name in MEMBERS if name.startswith(_V2 + "/") or name.endswith(_RECEIPTS))

# docs/p610-outcome-cost-presentation.md gives the pure output table and
# the accepted v2 Markdown identity separately from the JSON-only register.
MARKDOWN = {
    f"{directory}{repeat}/outcome-costs.md": pin
    for directory, pin in (
        (_PURE, (218_959, "4df6122951de6982976a74fa10ba7589fc6b967225fe4e413032cdde4dff1d9d")),
        (_V2, (397_929, "9173df3cd6d0921baf699c890d03f88ca61ad46c44ebe6aa0468b7a3b51b4d12")),
    )
    for repeat in ("", "-repeat")
}


def _check_plan(pins: Plan) -> None:
    _require(type(pins) is dict and tuple(pins) == MEMBERS, "outcome publication paths differ")
    total = 0
    for name, pin in pins.items():
        _require(
            type(name) is str
            and type(pin) is tuple
            and len(pin) == 2
            and type(pin[0]) is int
            and 0 < pin[0] <= MAX_FILE_BYTES
            and type(pin[1]) is str
            and re.fullmatch("[0-9a-f]{64}", pin[1]) is not None,
            "invalid outcome publication identity",
        )
        total += pin[0]
    _require(total <= MAX_BYTES, "outcome publication budget exceeded")
    for directory in (_PURE, _V2):
        for leaf in _OUTPUTS:
            _require(
                pins[f"{directory}/{leaf}"] == pins[f"{directory}-repeat/{leaf}"],
                "outcome repeat differs",
            )


def plan() -> Plan:
    """Choose eight literal register paths. A matching digest never admits an extra path."""
    register = derived_report_files.plan()
    pins: Plan = {}
    for name in MEMBERS:
        if name in MARKDOWN:
            pins[name] = MARKDOWN[name]
            continue
        role = _ROLES[name.partition("/")[2]]
        entry = register.get("artifacts/runs/" + name)
        if (
            type(entry) is not tuple
            or len(entry) != 4
            or entry[2:] != ("derived-outcome-costs", role)
        ):
            raise VerificationError("outcome registration differs")
        pins[name] = entry[0], entry[1]
    _check_plan(pins)
    return pins


def _stream(path: Path, size: int, expected: str, keep: bool) -> bytes:
    digest = hashlib.sha256()
    body = BytesIO()
    consumed = 0

    def consume(chunk: bytes) -> None:
        nonlocal consumed
        _require(0 < len(chunk) <= min(size - consumed, 64 * 1024), "invalid outcome block")
        digest.update(chunk)
        consumed += len(chunk)
        if keep:
            body.write(chunk)

    _read_once(path, (size,), consume)
    _require(consumed == size and digest.hexdigest() == expected, "outcome identity differs")
    return body.getvalue()


def verify(runs_dir: Path, pins: Plan, *, retain: bool) -> dict[str, bytes]:
    """Stream every physical copy. Return saved bytes only after the last identity check."""
    _check_plan(pins)
    bodies: dict[str, bytes] = {}
    try:
        for name, (size, expected) in pins.items():
            keep = retain and name in RETAINED
            body = _stream(runs_dir / name, size, expected, keep)
            if keep:
                bodies[name] = body
    except (OSError, ValueError):
        raise VerificationError("outcome publication verification refused") from None
    return bodies
