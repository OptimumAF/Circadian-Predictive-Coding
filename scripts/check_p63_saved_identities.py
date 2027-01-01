"""Compare saved P6.3 bytes to the frozen publication register, without interpreting them."""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys

REGISTER = (
    Path(__file__).absolute().parents[1]
    / "constraints"
    / "published-run-environments-2026-10-06.publications.json"
)
REGISTER_BLOB = "5e60a55791f8ad21e1687b1468428e2687cb29c2"
_REGISTER_LF_BYTES = 4_676_454
_REGISTER_CRLF_BYTES = 4_769_258
MAX_BYTES = 34_378_143
MAX_FILE_BYTES = 4_922_095
FAMILIES = (
    "p63-gating-pilot",
    "p63-replay-factor-pilot",
    "p63-sleep-factor-preflight",
    "p63-sleep-factor-development",
    "p63-schedule-factor-preflight",
    "p63-schedule-factor-development",
    "p63-combined-factor-preflight",
    "p63-combined-factor-development",
    "p63-parent-factor-preflight",
    "p63-parent-factor-development",
)
_ATTEMPTS = {"repeat": "-repeat", "original": ""}
_ROLES = {
    "audit": "saved_audit_with_possible_upstream_assertions",
    "request": "saved_request_declaration",
    "result": "saved_result_or_observation",
}
# The register orders each repeat before its original, then audit, request, result.
MEMBERS = {
    f"artifacts/runs/{family}{suffix}/{family.removeprefix('p63-')}.{role}.json": (
        family,
        attempt,
        role,
    )
    for family in FAMILIES
    for attempt, suffix in _ATTEMPTS.items()
    for role in _ROLES
}
Plan = dict[str, tuple[int, str]]


class VerificationError(ValueError):
    """A public refusal with no local evidence paths or body text."""


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise VerificationError(reason)


def _fingerprint(info: os.stat_result, *, cross_api: bool = False) -> tuple[int, ...]:
    _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "not a single regular file")
    _require(info.st_ino != 0, "missing file identity")
    _reject_link(info)
    fields = (info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns)
    # Windows lstat and fstat can report different ctime semantics. Compare each
    # API's own ctime across the read, and require all other fields to agree.
    if cross_api and os.name == "nt":
        return fields
    return (*fields, info.st_ctime_ns)


def _reject_link(info: os.stat_result) -> None:
    flags = getattr(info, "st_file_attributes", 0) or 0
    if stat.S_ISLNK(info.st_mode) or flags & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise VerificationError("link or reparse point")


def _inspect(path: Path) -> tuple[list[tuple[int, int]], os.stat_result]:
    # Walk from the anchor down, never resolving through a caller's link.
    _require(path.is_absolute() and ".." not in path.parts, "absolute physical path required")
    _require(not path.drive.startswith("\\\\") and path.anchor != "//", "local path required")
    if os.name == "nt" and any(":" in p or p.endswith((" ", ".")) for p in path.parts[1:]):
        raise VerificationError("noncanonical path")
    parents = []
    for directory in reversed(path.parents):
        info = os.lstat(directory)
        _reject_link(info)
        _require(stat.S_ISDIR(info.st_mode), "non-directory ancestor")
        parents.append((info.st_dev, info.st_ino))
    return parents, os.lstat(path)


def _read_once(path: Path, sizes: tuple[int, ...], consume: Callable[[bytes], None]) -> None:
    """Read the declared count once, with identity checks on both sides of the open."""
    parents, before = _inspect(path)
    original = _fingerprint(before)
    _require(before.st_size in sizes, "size mismatch")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        _require(
            _fingerprint(opened, cross_api=True) == _fingerprint(before, cross_api=True),
            "open identity mismatch",
        )
        remaining = before.st_size
        while remaining:
            limit = min(remaining, 64 * 1024)
            chunk = os.read(descriptor, limit)
            _require(0 < len(chunk) <= limit, "unexpected read length")
            consume(chunk)
            remaining -= len(chunk)
        _require(_fingerprint(os.fstat(descriptor)) == _fingerprint(opened), "descriptor changed")
    finally:
        os.close(descriptor)
    final_parents, after = _inspect(path)
    _require(parents == final_parents and _fingerprint(after) == original, "path changed")


def _check_identity(count: int, digest: str) -> None:
    _require(type(count) is int and 0 < count <= MAX_FILE_BYTES, "invalid byte count")
    _require(type(digest) is str and bool(re.fullmatch("[0-9a-f]{64}", digest)), "bad SHA-256")


def _check_plan(records: Plan) -> None:
    _require(tuple(records) == tuple(MEMBERS) and len(records) == 60, "membership mismatch")
    total = 0
    for count, digest in records.values():
        _check_identity(count, digest)
        total += count
    _require(total == MAX_BYTES, "aggregate size mismatch")


def _registered_plan(register: dict) -> Plan:
    publications = [row for row in register["publications"] if row["id"] in FAMILIES]
    _require(tuple(row["id"] for row in publications) == FAMILIES, "unexpected publication order")
    for row in publications:
        family = row["id"]
        expected = [name for name, member in MEMBERS.items() if member[0] == family]
        _require(row["original_paths"] == expected, "family membership mismatch")
        _require(
            row["prefixes"] == [f"artifacts/runs/{family}/", f"artifacts/runs/{family}-repeat/"],
            "family prefix mismatch",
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
        _require(name not in found and record["publication_ids"] == [family], "family mismatch")
        _require(saved["path"] == name and saved["origin_kind"] == _ROLES[role], "role mismatch")
        _require(
            saved["identity"] == identity and saved["analysis_key"] == identity["sha256"],
            "inconsistent saved identity",
        )
        found[name] = identity["byte_count"], identity["sha256"]
    _require(len(found) == len(MEMBERS), "missing register member")
    for family in FAMILIES:
        # A deterministic result has two locations. Its request and audit are per process.
        for role in _ROLES:
            base = f"artifacts/runs/{family}"
            filename = f"{family.removeprefix('p63-')}.{role}.json"
            identical = found[f"{base}/{filename}"] == found[f"{base}-repeat/{filename}"]
            _require(identical == (role == "result"), "unexpected repeat identity")
    return {name: found[name] for name in MEMBERS}


def load_register() -> Plan:
    """Admit only the original Git blob, including a uniform CRLF checkout of it."""
    raw = bytearray()
    try:
        _read_once(REGISTER, (_REGISTER_LF_BYTES, _REGISTER_CRLF_BYTES), raw.extend)
    except (OSError, ValueError):
        raise VerificationError("register read refused") from None
    if len(raw) == _REGISTER_CRLF_BYTES:
        canonical = raw.replace(b"\r\n", b"\n")
        _require(canonical.replace(b"\n", b"\r\n") == raw, "mixed register endings")
    else:
        canonical = raw
    _require(len(canonical) == _REGISTER_LF_BYTES, "unexpected register size")
    # SHA-1 here is the repository's existing Git object ID. Saved bodies use SHA-256.
    header = f"blob {len(canonical)}\0".encode("ascii")
    git_blob = hashlib.sha1(header, usedforsecurity=False)
    git_blob.update(canonical)
    _require(git_blob.hexdigest() == REGISTER_BLOB, "publication register changed")
    plan = _registered_plan(json.loads(canonical))
    _check_plan(plan)
    return plan


def _verify_file(runs_dir: Path, relative: str, count: int, sha256: str) -> None:
    if relative not in MEMBERS:
        raise VerificationError("unregistered path")
    _check_identity(count, sha256)
    path = runs_dir / relative.removeprefix("artifacts/runs/")
    digest = hashlib.sha256()
    try:
        _read_once(path, (count,), digest.update)
    except (OSError, UnicodeError):
        raise VerificationError("physical read refused") from None
    _require(digest.hexdigest() == sha256, "digest mismatch")


def verify(runs_dir: Path) -> dict:
    """Return a receipt only after all sixty bodies agree with the pinned plan."""
    records = load_register()
    _check_plan(records)
    families: dict[str, dict] = {family: {"original": {}, "repeat": {}} for family in FAMILIES}
    for name, (count, digest) in records.items():
        family, attempt, role = MEMBERS[name]
        try:
            _verify_file(runs_dir, name, count, digest)
        except VerificationError as error:
            raise VerificationError(f"{family} {attempt} {role}: {error}") from None
        families[family][attempt][role] = {"byte_count": count, "sha256": digest}
    return {
        "register_blob": REGISTER_BLOB,
        "file_count": len(records),
        "byte_count": MAX_BYTES,
        "families": families,
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    usage = "usage: check_p63_saved_identities.py --runs-dir ABSOLUTE_PHYSICAL_DIRECTORY"
    if args == ["--help"]:
        print(usage)
        return 0
    if len(args) != 2 or args[0] != "--runs-dir":
        print(usage, file=sys.stderr)
        return 2
    try:
        result = verify(Path(args[1]))
    except VerificationError as error:
        print(f"verification refused: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, separators=(",", ":"), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
