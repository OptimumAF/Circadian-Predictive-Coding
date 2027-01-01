"""Link paired derivative reports to the original saved requests and completion audits."""

from __future__ import annotations

from hashlib import sha256
import json
import re
from typing import Any

from src.app.historical_report_seals import verify_seals

_Pins = dict[str, tuple[int, str]]
_Row = dict[str, Any]

# Freeze the output order independently of the mapping order. Paths are relative to runs.
_REPORTS = (
    ("derived-matrix", "p69-confirmation-matrix", 180),
    ("derived-resources", "p610-resource-inventory", 120),
    ("derived-retention-costs", "p610-retention-costs", 180),
    ("derived-confirmation-report", "p611-confirmation-report", 180),
)
_EXTENSIONS = {
    "request": ".request.json",
    "result": ".result.json",
    "markdown": ".md",
    "audit": ".audit.json",
}
_ELAPSED = "derivative_validation_elapsed_seconds"


def _paths(root: str, suffix: str) -> dict[str, str]:
    stem = root.split("-", 1)[1]
    return {role: f"{root}{suffix}/{stem}{ext}" for role, ext in _EXTENSIONS.items()}


def _admit(pins: _Pins, bodies: dict[str, bytes]) -> None:
    names: set[str] = set()
    retained: set[str] = set()
    for _, root, _ in _REPORTS:
        for suffix in ("", "-repeat"):
            paths = _paths(root, suffix)
            names.update(paths.values())
            retained.update((paths["request"], paths["audit"]))
    if type(pins) is not dict or type(bodies) is not dict:
        raise ValueError("expected report pins and receipt bytes")
    if pins.keys() != names or bodies.keys() != retained:
        raise ValueError("report receipt membership differs")
    total = 0
    for name, pin in pins.items():
        if type(pin) is not tuple or len(pin) != 2:
            raise ValueError("invalid report identity")
        size, digest = pin
        if (
            type(size) is not int
            or not 0 < size <= 18 * 1024**2
            or type(digest) is not str
            or re.fullmatch("[0-9a-f]{64}", digest) is None
        ):
            raise ValueError("invalid report byte declaration")
        total += size
        if name in retained:
            raw = bodies[name]
            if (
                size > 32 * 1024
                or type(raw) is not bytes
                or len(raw) != size
                or sha256(raw).hexdigest() != digest
            ):
                raise ValueError("saved receipt bytes differ")
    if total > 100 * 1024**2:
        raise ValueError("report plan exceeds historical limit")


def _encode(value: object) -> bytes:
    """The stored writer used sorted, indented ASCII with one terminal LF."""
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")


def _receipt(raw: bytes) -> _Row:
    value = json.loads(raw.decode("ascii"))
    # Round-trip rejects duplicate keys as well as altered layout and numeric spelling.
    if type(value) is not dict or _encode(value) != raw:
        raise ValueError("expected a canonical saved report receipt")
    return value


def _identity(pin: tuple[int, str]) -> _Row:
    return {"byte_count": pin[0], "sha256": pin[1]}


def _completion(
    request: _Row, audit: _Row, directory: str, limit: int, identities: dict[str, _Row]
) -> bytes:
    elapsed = audit[_ELAPSED]
    files = {role: identities[role] for role in ("result", "markdown")}
    if (
        audit["status"] != "completed"
        or _encode(audit["request_identity"]) != _encode(identities["request"])
        or _encode(audit["files"]) != _encode(files)
        or type(elapsed) not in (float, int)
        or not 0 <= elapsed < limit
    ):
        raise ValueError("unbound or incomplete historical report")

    # Compare the entire publication declaration after removing just the recorded
    # process differences. Preserve JSON number and boolean types in this check.
    command = request["command"]
    if type(command) is not list or not command or type(command[-1]) is not str:
        raise ValueError("invalid historical report invocation")
    parent, sep, leaf = command[-1].replace("\\", "/").rpartition("/")
    if not sep or leaf != directory:
        raise ValueError("report command does not own this publication")
    stable_request = dict(request)
    del stable_request["started_utc"]
    stable_request["command"] = [*command[:-1], parent]
    stable_audit = dict(audit)
    del stable_audit["request_identity"], stable_audit[_ELAPSED]
    return _encode([stable_request, stable_audit])


def _project(pins: _Pins, bodies: dict[str, bytes]) -> list[_Row]:
    rows: list[_Row] = []
    for family, root, limit in _REPORTS:
        original = b""
        started = ""
        for attempt, suffix in (("original", ""), ("repeat", "-repeat")):
            paths = _paths(root, suffix)
            request = _receipt(bodies[paths["request"]])
            audit = _receipt(bodies[paths["audit"]])
            identities = {role: _identity(pins[name]) for role, name in paths.items()}
            stable = _completion(request, audit, root + suffix, limit, identities)
            seals = verify_seals(family, request, audit)
            if attempt == "original":
                original = stable
                started = request["started_utc"]
            elif (
                stable != original
                or started == request["started_utc"]
                or rows[-1][_ELAPSED] == audit[_ELAPSED]
            ):
                raise ValueError("saved report pair differs from its declared repetition")
            row = {
                "family": family,
                "attempt": attempt,
                "protocol_id": seals["protocol_id"],
                "validation_scope": seals["validation_scope"],
                "source_map_sha256": seals["source_map_sha256"],
                _ELAPSED: audit[_ELAPSED],
            }
            for role, identity in identities.items():
                row[f"{role}_bytes"] = identity["byte_count"]
                row[f"{role}_sha256"] = identity["sha256"]
            rows.append(row)
    return rows


def build_rows(pins: _Pins, bodies: dict[str, bytes]) -> list[_Row]:
    """Admit the complete two-attempt set before exposing eight public receipts."""
    try:
        _admit(pins, bodies)
        return _project(pins, bodies)
    except (LookupError, AttributeError, TypeError, ValueError, OverflowError, RecursionError):
        raise ValueError("invalid historical report receipts") from None
