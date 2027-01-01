"""Hash all four P6.7 bundles before admitting only their saved requests and audits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from scripts.check_p63_audit_links import _decode
from scripts.check_p63_saved_identities import (
    REGISTER,
    REGISTER_BLOB,
    Plan,
    VerificationError,
    _read_once,
    _REGISTER_CRLF_BYTES,
    _REGISTER_LF_BYTES,
    _require,
    _ROLES,
)

MAX_BYTES = 274_042_179
MAX_FILE_BYTES = 134_554_378
MAX_RECEIPT_BYTES = 1_039_853
FAMILIES = ("p67-confirmation-train", "p67-confirmation-scored")
_ATTEMPTS = {"repeat": "-repeat", "original": ""}
MEMBERS = {
    f"artifacts/runs/{family}{suffix}/{family.removeprefix('p67-')}.{role}.json": (
        family,
        attempt,
        role,
    )
    for family in FAMILIES
    for attempt, suffix in _ATTEMPTS.items()
    for role in _ROLES
}


def _check_plan(records: Plan) -> None:
    _require(type(records) is dict and tuple(records) == tuple(MEMBERS), "receipt paths differ")
    total = 0
    for name, pin in records.items():
        role = MEMBERS[name][2]
        maximum = MAX_FILE_BYTES if role == "result" else MAX_RECEIPT_BYTES
        _require(
            type(pin) is tuple
            and len(pin) == 2
            and type(pin[0]) is int
            and 0 < pin[0] <= maximum
            and type(pin[1]) is str
            and re.fullmatch("[0-9a-f]{64}", pin[1]) is not None,
            "invalid confirmation file identity",
        )
        total += pin[0]
    _require(total == MAX_BYTES, "confirmation byte total differs")
    for family in FAMILIES:
        for role in _ROLES:
            base = f"artifacts/runs/{family}"
            filename = f"{family.removeprefix('p67-')}.{role}.json"
            identical = records[f"{base}/{filename}"] == records[f"{base}-repeat/{filename}"]
            _require(identical == (role == "result"), "unexpected process repeat identity")


def _registered_plan(register: dict) -> Plan:
    publications = [row for row in register["publications"] if row["id"] in FAMILIES]
    _require(tuple(row["id"] for row in publications) == FAMILIES, "unexpected confirmation order")
    for row in publications:
        family = row["id"]
        expected = [name for name, member in MEMBERS.items() if member[0] == family]
        _require(row["original_paths"] == expected, "confirmation family membership differs")
        _require(
            row["prefixes"] == [f"artifacts/runs/{family}/", f"artifacts/runs/{family}-repeat/"],
            "confirmation declaration scope differs",
        )

    found: Plan = {}
    for record in register["records"]:
        name = record["path"]
        if name not in MEMBERS:
            _require(set(FAMILIES).isdisjoint(record["publication_ids"]), "unexpected member")
            continue
        family, _, role = MEMBERS[name]
        saved = record["original_saved_metadata"]
        identity = record["identity"]
        _require(
            name not in found
            and record["publication_ids"] == [family]
            and saved["path"] == name
            and saved["origin_kind"] == _ROLES[role]
            and saved["identity"] == identity
            and saved["analysis_key"] == identity["sha256"],
            "confirmation member or saved identity differs",
        )
        found[name] = identity["byte_count"], identity["sha256"]
    _require(found.keys() == MEMBERS.keys(), "missing confirmation member")
    ordered = {name: found[name] for name in MEMBERS}
    _check_plan(ordered)
    return ordered


def plan() -> Plan:
    """Bind the frozen publication register, accepting a uniform CRLF checkout."""
    raw = bytearray()
    try:
        _read_once(REGISTER, (_REGISTER_LF_BYTES, _REGISTER_CRLF_BYTES), raw.extend)
        canonical = raw.replace(b"\r\n", b"\n")
        _require(
            len(canonical) == _REGISTER_LF_BYTES
            and (raw == canonical or raw == canonical.replace(b"\n", b"\r\n")),
            "register line endings differ",
        )
        # This is the existing Git object ID. Published worker files use SHA-256.
        header = f"blob {len(canonical)}\0".encode("ascii")
        blob = hashlib.sha1(header, usedforsecurity=False)
        blob.update(canonical)
        _require(blob.hexdigest() == REGISTER_BLOB, "publication register changed")
        return _registered_plan(json.loads(canonical))
    except (ValueError, OSError, TypeError, KeyError, RecursionError):
        raise VerificationError("confirmation register refused") from None


def _verify_file(path: Path, pin: tuple[int, str], keep: bytearray | None) -> None:
    count = 0
    digest = hashlib.sha256()

    def consume(chunk: bytes) -> None:
        nonlocal count
        _require(0 < len(chunk) <= 64 * 1024 and count + len(chunk) <= pin[0], "bad chunk")
        digest.update(chunk)
        count += len(chunk)
        if keep is not None:
            keep.extend(chunk)

    _read_once(path, (pin[0],), consume)
    _require((count, digest.hexdigest()) == pin, "confirmation file pin differs")


def verify(runs_dir: Path, plan: Plan, *, retain: bool) -> dict[str, dict]:
    """Read every member once per pass. Results always flow only into their hashers."""
    _check_plan(plan)
    _require(type(retain) is bool, "invalid retention flag")
    receipts: dict[str, bytes] = {}
    for name, (_, _, role) in MEMBERS.items():
        keep = bytearray() if retain and role in ("request", "audit") else None
        try:
            _verify_file(runs_dir / name.removeprefix("artifacts/runs/"), plan[name], keep)
        except (OSError, ValueError):
            raise VerificationError("confirmation file verification refused") from None
        if keep is not None:
            receipts[name] = bytes(keep)

    # A late digest mismatch must refuse the entire batch before its first parse.
    return {name: _decode(body) for name, body in receipts.items()}
