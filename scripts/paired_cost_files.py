"""Verify two public P6.11 exports without opening the reports or other listed outputs."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re

from scripts.check_p63_audit_links import _decode
from scripts.check_p63_saved_identities import (
    VerificationError,
    _check_identity,
    _read_once,
    _require,
)

INTERVALS = "pdf/p611-intervals-1052/intervals.json"
INTERVAL_MANIFEST = "pdf/p611-intervals-1052/manifest.json"
COSTS = "p611-cost-index-1059/costs.csv"
COST_MANIFEST = "p611-cost-index-1059/manifest.json"
# Four paths relative to the physical output root. No member name comes from a saved body.
PINS = {
    INTERVAL_MANIFEST: (1_255, "65c3193f8e8e5ce422cd222982734cb4d7218e71b583f0bdc57a3d8556ec4730"),
    INTERVALS: (654_082, "42f6945b8f9bf4652bf8a97e808898ec55d90eede180b5deafb2905444e703bb"),
    COST_MANIFEST: (424, "730fe89f36a645a4d7dfc68a6847e0d093762cbeefa0634b3bd27d483c502e0e"),
    COSTS: (32_922, "24a491209a16c122b87cc545911f38421890d8e11c9180ba7650af60e40c0c31"),
}

# Tracked declaration identities in intervals-view.md and cost-index.md are metadata only.
_REPORT = (7_537_678, "363ed97dba808281d13224526b4b36614ae452188cade256992b530b6ab03088")
UPSTREAM = {
    INTERVALS: {
        f"p611-confirmation-report{suffix}/confirmation-report.result.json": _REPORT
        for suffix in ("", "-repeat")
    },
    COSTS: {
        "p611-confirmation-report-cost-input.json": (
            1_608_771,
            "865112555b1323aeb873521053e51cc163b142ca82a6aa4a4d72aa08b01a3383",
        )
    },
}
_LIMITS = {
    INTERVAL_MANIFEST: 8192,
    INTERVALS: 654_082,
    COST_MANIFEST: 8192,
    COSTS: 32_922,
}
_SVG = {f"{number:02d}.svg" for number in range(1, 7)}


def _identity(entry: object, limit: int) -> tuple[int, str]:
    if type(entry) is not dict or entry.keys() != {"bytes", "sha256"}:
        raise VerificationError("invalid manifest entry")
    size, digest = entry["bytes"], entry["sha256"]
    # This describes upstream bytes, some larger than any physical input
    # admitted by verify(). Never pass a declaration to the file reader.
    _require(type(size) is int and 0 < size <= limit, "invalid declared member size")
    _require(type(digest) is str and re.fullmatch("[a-f0-9]{64}", digest) is not None, "bad digest")
    return size, digest


def _check_manifest(name: str, raw: bytes) -> None:
    record = _decode(raw)
    fields = {"schema", "inputs", "outputs", "python"}
    if name == INTERVAL_MANIFEST:
        fields.update(("page_count", "reportlab"))
        schema = "p611-intervals-export-v1"
        payload = INTERVALS
        members = {"intervals.json", "intervals.pdf", *_SVG}
        limit = 32 * 1024 * 1024
        _require(type(record["page_count"]) is int and record["page_count"] == 6, "page mismatch")
        versions: tuple[str, ...] = ("python", "reportlab")
    else:
        schema = "p611-cost-index-export-v1"
        payload = COSTS
        members = {"costs.csv", "index.md"}
        limit = 128 * 1024
        versions = ("python",)

    _require(record.keys() == fields and record["schema"] == schema, "source schema differs")
    for key in versions:
        version = record[key]
        _require(type(version) is str and bool(version.strip()), "missing producer version")
    inputs, outputs = record["inputs"], record["outputs"]
    _require(
        type(inputs) is dict and inputs.keys() == UPSTREAM[payload].keys(), "input set differs"
    )
    _require(type(outputs) is dict and outputs.keys() == members, "output set differs")
    for source, pin in UPSTREAM[payload].items():
        _require(_identity(inputs[source], pin[0]) == pin, "source declaration differs")
    for member, entry in outputs.items():
        identity = _identity(entry, limit)
        if member == Path(payload).name:
            _require(identity == PINS[payload], "payload does not belong to its manifest")


def _read(path: Path, pin: tuple[int, str], *, retain: bool) -> bytes:
    raw = bytearray()
    digest = sha256()
    seen = 0

    def consume(chunk: bytes) -> None:
        nonlocal seen
        _require(0 < len(chunk) <= 64 * 1024 and seen + len(chunk) <= pin[0], "bad read length")
        digest.update(chunk)
        seen += len(chunk)
        if retain:
            raw.extend(chunk)

    _read_once(path, (pin[0],), consume)
    _require((seen, digest.hexdigest()) == pin, "paired publication identity differs")
    return bytes(raw)


def verify(output_root: Path, *, retain: bool) -> dict[str, bytes]:
    """Check the same four identities on admission and completion, retaining only two payloads."""
    _require(type(retain) is bool and PINS.keys() == _LIMITS.keys(), "invalid paired input plan")
    for name, limit in _LIMITS.items():
        pin = PINS[name]
        _require(type(pin) is tuple and len(pin) == 2, "invalid byte pin")
        _check_identity(*pin)
        _require(pin[0] <= limit, "paired file too large")

    manifests: dict[str, bytes] = {}
    payloads: dict[str, bytes] = {}
    try:
        for name in _LIMITS:
            manifest = name in (INTERVAL_MANIFEST, COST_MANIFEST)
            body = _read(output_root / name, PINS[name], retain=retain or manifest)
            if manifest:
                manifests[name] = body
            elif retain:
                payloads[name] = body
        # Refuse any late mismatch before decoding even the first completion declaration.
        for name, raw in manifests.items():
            _check_manifest(name, raw)
    except (KeyError, TypeError, OSError, ValueError):
        raise VerificationError("paired publication verification refused") from None
    return payloads
