"""Bind eight report bundles. Only the small request and audit receipts can leave a pass."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re

from scripts import derived_report_files
from scripts.check_p63_saved_identities import VerificationError, _read_once, _require

Plan = dict[str, tuple[int, str]]
MAX_BYTES = 100 * 1024 * 1024
MAX_FILE_BYTES = 18 * 1024 * 1024
MAX_RECEIPT_BYTES = 32 * 1024

# Each original guide's paired-output table pins Markdown outside the JSON register.
# docs/p69-confirmation-matrix.md, docs/p610-resource-inventory.md,
# docs/p610-retention-costs.md and docs/p611-confirmation-report.md, respectively.
_REPORTS = {
    "p69-confirmation-matrix": (
        "derived-matrix",
        749_183,
        "8acd86ca2566b3b40e55fa5aa9bd30944162a720f6950e6a56472e03c3f742a0",
    ),
    "p610-resource-inventory": (
        "derived-resources",
        2_359_993,
        "acaab45960dd448def9568a13aaa9a68d7000904973e50e9db771346e8b5b48b",
    ),
    "p610-retention-costs": (
        "derived-retention-costs",
        329_301,
        "cc9ba656aba1f3166e6ffd7c13092f41a84ca25add927036b9c199156cac5afb",
    ),
    "p611-confirmation-report": (
        "derived-confirmation-report",
        2_958_568,
        "c989df16853868e910bf99303470927d17c6f01ed86e5dd004d35692bf03fddc",
    ),
}
_ROLES = {
    ".request.json": "saved_request_declaration",
    ".audit.json": "saved_audit_with_possible_upstream_assertions",
    ".result.json": "saved_result_or_observation",
}
_STEMS = {
    f"{directory}{suffix}/{directory.split('-', 1)[1]}": family
    for directory, (family, _, _) in _REPORTS.items()
    for suffix in ("", "-repeat")
}
MARKDOWN = {
    stem + ".md": _REPORTS[stem.partition("/")[0].removesuffix("-repeat")][1:] for stem in _STEMS
}
MEMBERS = tuple(stem + extension for stem in _STEMS for extension in (*_ROLES, ".md"))


def _check_plan(pins: Plan) -> None:
    _require(type(pins) is dict and tuple(pins) == MEMBERS, "report receipt paths differ")
    total = 0
    for name, pin in pins.items():
        _require(type(name) is str and type(pin) is tuple and len(pin) == 2, "invalid receipt pin")
        size, digest = pin
        limit = (
            MAX_RECEIPT_BYTES if name.endswith((".request.json", ".audit.json")) else MAX_FILE_BYTES
        )
        _require(
            type(size) is int
            and 0 < size <= limit
            and type(digest) is str
            and re.fullmatch("[0-9a-f]{64}", digest) is not None,
            "invalid receipt identity",
        )
        total += size
    _require(total <= MAX_BYTES, "report aggregate exceeds limit")
    for directory in _REPORTS:
        for extension in (".result.json", ".md"):
            leaf = directory.split("-", 1)[1] + extension
            _require(
                pins[f"{directory}/{leaf}"] == pins[f"{directory}-repeat/{leaf}"], "repeat differs"
            )


def plan() -> Plan:
    """Select exactly 24 registered identities and eight original guide identities."""
    register = derived_report_files.plan()
    pins: Plan = {}
    for stem, family in _STEMS.items():
        for extension, role in _ROLES.items():
            name = stem + extension
            entry = register.get("artifacts/runs/" + name)
            if type(entry) is not tuple or len(entry) != 4 or entry[2:] != (family, role):
                raise VerificationError("report receipt registration differs")
            pins[name] = entry[0], entry[1]
        pins[stem + ".md"] = MARKDOWN[stem + ".md"]
    _check_plan(pins)
    return pins


def _stream(path: Path, size: int, expected: str, keep: bool) -> bytes:
    digest = hashlib.sha256()
    body = bytearray()
    consumed = 0

    def consume(chunk: bytes) -> None:
        nonlocal consumed
        _require(0 < len(chunk) <= min(size - consumed, 64 * 1024), "invalid report block")
        digest.update(chunk)
        consumed += len(chunk)
        if keep:
            body.extend(chunk)

    _read_once(path, (size,), consume)
    _require(consumed == size and digest.hexdigest() == expected, "report identity differs")
    return bytes(body)


def verify(runs_dir: Path, pins: Plan, *, retain: bool) -> dict[str, bytes]:
    """Verify all 32 physical paths even when canonical and repeat digests agree."""
    _check_plan(pins)
    receipts: dict[str, bytes] = {}
    try:
        for name, (size, expected) in pins.items():
            keep = retain and name.endswith((".request.json", ".audit.json"))
            body = _stream(runs_dir / name, size, expected, keep)
            if keep:
                receipts[name] = body
    except (OSError, ValueError):
        raise VerificationError("report receipt byte verification refused") from None
    return receipts
