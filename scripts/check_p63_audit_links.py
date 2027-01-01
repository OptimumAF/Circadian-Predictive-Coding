"""Check historical P6.3 audit links without opening any result body.

Run as a module with --runs-dir pointing to the physical directory that holds
the twenty run folders. An identity match alone does not validate measured work.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

from scripts.check_p63_saved_identities import (
    FAMILIES,
    MEMBERS,
    REGISTER_BLOB,
    Plan,
    VerificationError,
    _check_plan,
    _read_once,
    load_register,
)
from src.app.historical_p63_audit import audit_summary

MAX_BYTES = 429_607
MAX_FILE_BYTES = 47_939
_ATTEMPT_METADATA = {
    "started_utc",
    "platform",
    "processor",
    "python_version",
    "numpy_version",
    "command",
}


def _unique(pairs: list[tuple[str, object]]) -> dict:
    values = {}
    for key, value in pairs:
        if key in values:
            raise VerificationError("duplicate member")
        values[key] = value
    return values


def _finite(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise VerificationError("nonfinite number")
    return value


def _decode(body: bytes) -> dict:
    try:
        value = json.loads(
            body.decode("utf-8"),
            object_pairs_hook=_unique,
            parse_float=_finite,
            parse_constant=_finite,
        )
        if type(value) is not dict:
            raise VerificationError("object required")
        # Reject unpaired surrogate escapes even in fields omitted from the public view.
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, RecursionError, OverflowError):
        raise VerificationError("invalid request or audit JSON") from None
    return value


def _acquire(runs_dir: Path, plan: Plan) -> dict[str, bytes]:
    _check_plan(plan)
    selected = [name for name in plan if MEMBERS[name][2] in ("request", "audit")]
    sizes = [plan[name][0] for name in selected]
    if len(selected) != 40 or sum(sizes) != MAX_BYTES or max(sizes) > MAX_FILE_BYTES:
        raise VerificationError("request/audit bounds differ")

    admitted = {}
    for name in selected:
        count, expected = plan[name]
        family, attempt, role = MEMBERS[name]
        path = runs_dir / name.removeprefix("artifacts/runs/")
        raw = bytearray()
        try:
            _read_once(path, (count,), raw.extend)
        except (OSError, ValueError):
            raise VerificationError(f"{family} {attempt} {role}: physical read refused") from None
        if len(raw) != count or hashlib.sha256(raw).hexdigest() != expected:
            raise VerificationError(f"{family} {attempt} {role}: identity mismatch")
        admitted[name] = bytes(raw)
    return admitted


def _declarations(request: dict) -> str:
    # Paths and host declarations can vary while the experimental inputs remain fixed.
    fixed = {key: value for key, value in request.items() if key not in _ATTEMPT_METADATA}
    if "command" in request:
        command = request["command"]
        if (
            type(command) is not list
            or not command
            or any(type(item) is not str for item in command)
        ):
            raise VerificationError("invalid command declaration")
        fixed["command"] = command[1:]
    # Keep bool/int and integer/float differences visible during this comparison.
    return json.dumps(fixed, sort_keys=True, separators=(",", ":"), allow_nan=False)


def verify(runs_dir: Path) -> dict:
    """Bind the forty byte identities before decoding the first pair."""
    plan = load_register()
    saved = _acquire(runs_dir, plan)
    paths = {member: name for name, member in MEMBERS.items()}
    families: dict[str, dict] = {}
    for family in FAMILIES:
        summaries = {}
        declarations = {}
        for attempt in ("original", "repeat"):
            request_name = paths[family, attempt, "request"]
            audit_name = paths[family, attempt, "audit"]
            result_name = paths[family, attempt, "result"]
            try:
                request = _decode(saved[request_name])
                audit = _decode(saved[audit_name])
                if (
                    audit["request_sha256"] != plan[request_name][1]
                    or audit["result_sha256"] != plan[result_name][1]
                ):
                    raise VerificationError("audit link mismatch")
                declarations[attempt] = _declarations(request)
                summary = audit_summary(family, request, audit, plan)
            except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
                # Do not expose producer-declared commands, paths or parser input in a refusal.
                raise VerificationError(f"{family} {attempt}: audit linkage refused") from None
            summaries[attempt] = {
                **summary,
                "request_sha256": plan[request_name][1],
                "audit_sha256": plan[audit_name][1],
                "result_sha256": plan[result_name][1],
            }
        if declarations["original"] != declarations["repeat"]:
            raise VerificationError(f"{family}: repeated experiment declarations differ")
        families[family] = summaries
    return {
        "register_blob": REGISTER_BLOB,
        "file_count": len(saved),
        "byte_count": MAX_BYTES,
        "families": families,
    }


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    usage = "usage: python -m scripts.check_p63_audit_links --runs-dir ABSOLUTE_PHYSICAL_DIRECTORY"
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
    print(json.dumps(result, separators=(",", ":"), sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
