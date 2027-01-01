"""Bind the eleven Partial publication families and stream every saved member as opaque bytes."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from scripts.check_p63_saved_identities import (
    REGISTER,
    REGISTER_BLOB,
    VerificationError,
    _read_once,
    _REGISTER_CRLF_BYTES,
    _REGISTER_LF_BYTES,
    _require,
)

Plan = dict[str, tuple[int, str, str, str]]
MAX_BYTES = 696_611_006
MAX_FILE_BYTES = 112_635_395

# These are publication IDs and literal declaration stems, not filesystem globs.
_PREFIXES = {
    "derived-matrix": "artifacts/runs/p69-confirmation-matrix",
    "derived-resources": "artifacts/runs/p610-resource-inventory",
    "derived-retention-costs": "artifacts/runs/p610-retention-costs",
    "derived-outcome-costs": "artifacts/runs/p610-outcome-cost",
    "derived-cost-join": "artifacts/runs/p611-confirmation-cost",
    "derived-confirmation-report": "artifacts/runs/p611-confirmation-report",
    "derived-confirmation-findings": "artifacts/runs/p612-confirmation-findings",
    "derived-development-findings": "artifacts/runs/p612-development-findings",
    "derived-confirmation-activity": "artifacts/runs/p612-confirmation-activity",
    "derived-pilot-variability": "artifacts/runs/p67-pilot",
    "derived-precision-feasibility": "artifacts/runs/p67-precision",
}
FAMILIES = tuple(_PREFIXES)
COUNTS = dict(zip(FAMILIES, (11, 11, 11, 28, 5, 10, 11, 15, 13, 41, 34), strict=True))
ROLES = {
    "saved_result_or_observation": 155,
    "saved_audit_with_possible_upstream_assertions": 20,
    "saved_request_declaration": 11,
    "saved_journal_assertions": 4,
}
_NAME = re.compile(r"artifacts/runs/(?:[A-Za-z0-9_-]+/)*(?:[A-Za-z0-9_-]+\.)+jsonl?")


def _check_plan(records: Plan) -> None:
    _require(type(records) is dict and len(records) == 190, "expected 190 report paths")
    families: Counter[str] = Counter()
    roles: Counter[str] = Counter()
    previous = ""
    total = 0
    for name, pin in records.items():
        _require(
            type(name) is str and name > previous and _NAME.fullmatch(name) is not None,
            "invalid path or register order",
        )
        _require(type(pin) is tuple and len(pin) == 4, "invalid report pin")
        size, digest, family, role = pin
        _require(
            type(size) is int
            and 0 < size <= MAX_FILE_BYTES
            and type(digest) is str
            and re.fullmatch("[0-9a-f]{64}", digest) is not None
            and type(family) is str
            and family in _PREFIXES
            and name.startswith(_PREFIXES[family])
            and type(role) is str
            and role in ROLES,
            "invalid report identity or scope",
        )
        total += size
        families[family] += 1
        roles[role] += 1
        previous = name
    _require(total == MAX_BYTES, "aggregate byte count differs")
    _require(families == COUNTS and roles == ROLES, "family or origin coverage differs")


def _owners(register: dict) -> dict[str, str]:
    declared = [item for item in register["publications"] if item["id"] in FAMILIES]
    _require(tuple(item["id"] for item in declared) == FAMILIES, "derived family order differs")
    owners: dict[str, str] = {}
    for item in declared:
        family = item["id"]
        names = item["original_paths"]
        _require(
            item["prefixes"] == [_PREFIXES[family]]
            and type(names) is list
            and len(names) == COUNTS[family]
            and names == sorted(names),
            "derived report declarations differ",
        )
        for name in names:
            _require(name not in owners, "repeated report path")
            owners[name] = family
    return owners


def _registered_plan(register: dict) -> Plan:
    owners = _owners(register)
    found: Plan = {}
    # Keep the exact registry record order across families. Equal digests do not merge paths.
    for record in register["records"]:
        name = record["path"]
        ids = record["publication_ids"]
        if name not in owners:
            _require(set(FAMILIES).isdisjoint(ids), "unlisted report publication member")
            continue
        saved = record["original_saved_metadata"]
        identity = record["identity"]
        family = owners[name]
        _require(
            name not in found
            and ids == [family]
            and saved["path"] == name
            and saved["identity"] == identity
            and saved["analysis_key"] == identity["sha256"],
            "report member identity differs",
        )
        found[name] = identity["byte_count"], identity["sha256"], family, saved["origin_kind"]
    _require(found.keys() == owners.keys(), "missing publication register member")
    _check_plan(found)
    return found


def plan() -> Plan:
    """Admit the fixed Git blob from a physical LF or uniform CRLF checkout."""
    raw = bytearray()
    try:
        _read_once(REGISTER, (_REGISTER_LF_BYTES, _REGISTER_CRLF_BYTES), raw.extend)
        canonical = raw.replace(b"\r\n", b"\n")
        _require(
            len(canonical) == _REGISTER_LF_BYTES
            and (raw == canonical or raw == canonical.replace(b"\n", b"\r\n")),
            "register line endings differ",
        )
        # The SHA-1 identifies the registered Git blob. Saved objects use SHA-256.
        git_blob = hashlib.sha1(f"blob {len(canonical)}\0".encode("ascii"), usedforsecurity=False)
        git_blob.update(canonical)
        _require(git_blob.hexdigest() == REGISTER_BLOB, "publication register changed")
        return _registered_plan(json.loads(canonical))
    except (OSError, ValueError, TypeError, RecursionError, KeyError):
        raise VerificationError("derived report register refused") from None


def _verify_file(path: Path, size: int, expected: str) -> None:
    consumed = 0
    digest = hashlib.sha256()

    def consume(chunk: bytes) -> None:
        nonlocal consumed
        _require(0 < len(chunk) <= 64 * 1024 and consumed + len(chunk) <= size, "bad block")
        digest.update(chunk)
        consumed += len(chunk)

    _read_once(path, (size,), consume)
    _require(consumed == size and digest.hexdigest() == expected, "derived report pin differs")


def verify(runs_dir: Path, plan: Plan) -> None:
    """Verify the full registered projection without interpreting or retaining a member."""
    _check_plan(plan)
    for name, (size, digest, _, _) in plan.items():
        try:
            _verify_file(runs_dir / name.removeprefix("artifacts/runs/"), size, digest)
        except (OSError, ValueError):
            raise VerificationError("derived publication byte verification refused") from None
