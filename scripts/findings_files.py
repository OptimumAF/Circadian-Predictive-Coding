"""Stream both P6.12 publications as bytes. No saved report or journal is decoded."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from scripts.check_p63_saved_identities import (
    REGISTER,
    REGISTER_BLOB,
    Plan,
    VerificationError,
    _read_once,
    _REGISTER_CRLF_BYTES,
    _REGISTER_LF_BYTES,
    _require,
)

REGISTERED_BYTES = 1_617_769_106
MAX_FILE_BYTES = 322_781_259
RESULT = (322_781_259, "a090ecf6c16bd20c46af71b6bb625aec7f5cabd5b53fdb114bcb482f6468e743")
MARKDOWN = (1_305_992, "5110e724a82452d7d7d53bb8ffd4f4ee654f9bc6e38be6b6a54812d2248dd8af")
TOTAL_BYTES = 1_622_993_074

_FIXED, _CURRENT = FAMILIES = ("derived-fixed-findings", "derived-current-findings")
_BASE = "artifacts/runs/p612-complete-findings"
_OBSERVER = "artifacts/runs/p612-current-findings"
_PREFIXES = {_FIXED: [f"{_BASE}-v3"], _CURRENT: [f"{_BASE}-current", _OBSERVER]}
_PURE = (f"{_BASE}-v3-pure", f"{_BASE}-v3-repeat-pure")
_PUBLISHED = (f"{_BASE}-current-v2", f"{_BASE}-current-v2-repeat")
MARKDOWN_PATHS = tuple(f"{directory}/findings.md" for directory in (*_PURE, *_PUBLISHED))


def _members() -> dict[str, str]:
    fixed = [f"{_BASE}-v3-actual-validation.json"]
    for directory in _PURE:
        fixed.extend((f"{directory}/findings.result.json", f"{directory}/operation.json"))

    publication = (
        "findings.audit.json",
        "findings.request.json",
        "findings.result.json",
        "independent-readback.operation.json",
        "independent-readback.trace.jsonl",
        "publication.operation.json",
        "publication.trace.jsonl",
    )
    current = [f"{directory}/{name}" for directory in reversed(_PUBLISHED) for name in publication]
    # The first observer failed. Keep its four saved members but never use its Markdown.
    current.extend(f"{_BASE}-current/{name}" for name in (*publication[:3], publication[-1]))
    current.extend(
        f"{_OBSERVER}-{name}.json"
        for name in (
            "actual-failure",
            "audit-command",
            "first-attempt-preservation",
            "first-attempt-snapshots/src__config__p612_findings_publication",
            "handoff-command",
            "handoff-validation",
            "new-checks",
            "observer-v2-check-command",
            "observer-v2-checks",
            "observer-v2-source",
            "original-acceptance-audit",
            "related-checks",
            "source",
            "static-checks",
            "v2-actual-validation",
        )
    )
    return {**dict.fromkeys(fixed, _FIXED), **dict.fromkeys(current, _CURRENT)}


_MEMBERS = _members()


def _kind(name: str) -> str:
    if name.endswith("findings.request.json"):
        return "saved_request_declaration"
    if name.endswith(".trace.jsonl"):
        return "saved_journal_assertions"
    if name.endswith(("findings.audit.json", "-audit-command.json", "-acceptance-audit.json")):
        return "saved_audit_with_possible_upstream_assertions"
    return "saved_result_or_observation"


def _check_plan(records: Plan) -> None:
    expected = (*_MEMBERS, *MARKDOWN_PATHS)
    _require(type(records) is dict and tuple(records) == expected, "unexpected findings paths")
    total = 0
    for name, pin in records.items():
        _require(
            type(pin) is tuple
            and len(pin) == 2
            and type(pin[0]) is int
            and 0 < pin[0] <= MAX_FILE_BYTES
            and type(pin[1]) is str
            and re.fullmatch("[0-9a-f]{64}", pin[1]) is not None,
            "invalid findings pin",
        )
        if name in MARKDOWN_PATHS:
            _require(pin == MARKDOWN, "unexpected findings Markdown identity")
        else:
            total += pin[0]
            if name.endswith("/findings.result.json"):
                _require(pin == RESULT, "unexpected findings result identity")
    _require(total == REGISTERED_BYTES and total + 4 * MARKDOWN[0] == TOTAL_BYTES, "size differs")


def _registered_plan(register: dict) -> Plan:
    publications = [row for row in register["publications"] if row["id"] in FAMILIES]
    _require(tuple(row["id"] for row in publications) == FAMILIES, "unexpected publication order")
    for row in publications:
        family = row["id"]
        expected = [name for name, owner in _MEMBERS.items() if owner == family]
        _require(row["original_paths"] == expected, "unexpected findings family membership")
        _require(row["prefixes"] == _PREFIXES[family], "publication scope differs")

    found: Plan = {}
    for record in register["records"]:
        name = record["path"]
        if name not in _MEMBERS:
            _require(set(FAMILIES).isdisjoint(record["publication_ids"]), "extra findings record")
            continue
        saved = record["original_saved_metadata"]
        identity = record["identity"]
        _require(
            name not in found
            and record["publication_ids"] == [_MEMBERS[name]]
            and saved["path"] == name
            and saved["origin_kind"] == _kind(name)
            and saved["identity"] == identity
            and saved["analysis_key"] == identity["sha256"],
            "findings record binding differs",
        )
        found[name] = identity["byte_count"], identity["sha256"]
    _require(found.keys() == _MEMBERS.keys(), "missing registered findings entry")
    return {name: found[name] for name in _MEMBERS}


def plan() -> Plan:
    """Bind the #1018 register and the four accepted Markdown paths in the development log."""
    raw = bytearray()
    try:
        _read_once(REGISTER, (_REGISTER_LF_BYTES, _REGISTER_CRLF_BYTES), raw.extend)
        canonical = raw.replace(b"\r\n", b"\n")
        _require(
            len(canonical) == _REGISTER_LF_BYTES
            and (raw == canonical or raw == canonical.replace(b"\n", b"\r\n")),
            "invalid register line endings",
        )
        header = f"blob {len(canonical)}\0".encode("ascii")
        digest = hashlib.sha1(header, usedforsecurity=False)
        digest.update(canonical)
        _require(digest.hexdigest() == REGISTER_BLOB, "publication register differs")
        records = _registered_plan(json.loads(canonical))
        records.update(dict.fromkeys(MARKDOWN_PATHS, MARKDOWN))
        _check_plan(records)
        return records
    except (OSError, KeyError, ValueError, TypeError, RecursionError):
        raise VerificationError("findings register refused") from None


def _verify_file(path: Path, pin: tuple[int, str], keep: bytearray | None) -> None:
    digest = hashlib.sha256()
    count = 0

    def consume(block: bytes) -> None:
        nonlocal count
        if not 0 < len(block) <= 64 * 1024 or count + len(block) > pin[0]:
            raise VerificationError("invalid findings read")
        digest.update(block)
        count += len(block)
        if keep is not None:
            keep.extend(block)

    _read_once(path, (pin[0],), consume)
    _require((count, digest.hexdigest()) == pin, "findings identity differs")


def verify(runs_dir: Path, plan: Plan, *, retain: bool) -> bytes:
    """Check each physical file once. Retain only the accepted fixed Markdown on the first pass."""
    _check_plan(plan)
    _require(type(retain) is bool, "invalid retention flag")
    retained = bytearray()
    for name, pin in plan.items():
        keep = retained if retain and name == MARKDOWN_PATHS[0] else None
        try:
            _verify_file(runs_dir / name.removeprefix("artifacts/runs/"), pin, keep)
        except (OSError, ValueError):
            raise VerificationError("findings source verification refused") from None
    return bytes(retained)
