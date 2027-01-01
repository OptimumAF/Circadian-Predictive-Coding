"""Admit two invented public payloads through an inert four-file read port."""

from collections import Counter
from collections.abc import Callable
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import pytest

from scripts import paired_cost_files as files

INTERVAL_DIR = "pdf/p611-intervals-1052"
COST_DIR = "p611-cost-index-1059"
INTERVAL_MANIFEST = f"{INTERVAL_DIR}/manifest.json"
COST_MANIFEST = f"{COST_DIR}/manifest.json"
INTERVALS = f"{INTERVAL_DIR}/intervals.json"
COSTS = f"{COST_DIR}/costs.csv"
PAYLOADS = {INTERVALS: b'{"invented":true}\n', COSTS: b"x"}
Body = dict[str, Any]


def test_public_members_and_exact_receiver_pins() -> None:
    assert files.PINS == {
        INTERVAL_MANIFEST: (
            1255,
            "65c3193f8e8e5ce422cd222982734cb4d7218e71b583f0bdc57a3d8556ec4730",
        ),
        INTERVALS: (
            654_082,
            "42f6945b8f9bf4652bf8a97e808898ec55d90eede180b5deafb2905444e703bb",
        ),
        COST_MANIFEST: (
            424,
            "730fe89f36a645a4d7dfc68a6847e0d093762cbeefa0634b3bd27d483c502e0e",
        ),
        COSTS: (
            32_922,
            "24a491209a16c122b87cc545911f38421890d8e11c9180ba7650af60e40c0c31",
        ),
    }
    report_pin = (7_537_678, "363ed97dba808281d13224526b4b36614ae452188cade256992b530b6ab03088")
    declaration = {"bytes": report_pin[0], "sha256": report_pin[1]}
    assert files._identity(declaration, report_pin[0]) == report_pin
    with pytest.raises(ValueError):
        files._identity(declaration, report_pin[0] - 1)
    assert files.UPSTREAM == {
        INTERVALS: {
            "p611-confirmation-report/confirmation-report.result.json": report_pin,
            "p611-confirmation-report-repeat/confirmation-report.result.json": report_pin,
        },
        COSTS: {
            "p611-confirmation-report-cost-input.json": (
                1_608_771,
                "865112555b1323aeb873521053e51cc163b142ca82a6aa4a4d72aa08b01a3383",
            )
        },
    }


def _pin(raw: bytes) -> tuple[int, str]:
    return len(raw), sha256(raw).hexdigest()


def _identity(raw: bytes) -> Body:
    size, digest = _pin(raw)
    return {"bytes": size, "sha256": digest}


def _encode(value: Body) -> bytes:
    return (json.dumps(value, separators=(",", ":")) + "\n").encode()


def _invented(monkeypatch: pytest.MonkeyPatch, fault: str = "") -> dict[str, bytes]:
    reports = {
        f"p611-confirmation-report{suffix}/confirmation-report.result.json": b"synthetic pair"
        for suffix in ("", "-repeat")
    }
    costs = {"p611-confirmation-report-cost-input.json": b"synthetic vector"}
    monkeypatch.setattr(
        files,
        "UPSTREAM",
        {
            INTERVALS: {name: _pin(raw) for name, raw in reports.items()},
            COSTS: {name: _pin(raw) for name, raw in costs.items()},
        },
    )
    interval_manifest: Body = {
        "schema": "p611-intervals-export-v1",
        "inputs": {name: _identity(raw) for name, raw in reports.items()},
        "outputs": {
            "intervals.json": _identity(PAYLOADS[INTERVALS]),
            "intervals.pdf": _identity(b"unopened pdf"),
            **{f"{i:02}.svg": _identity(f"unopened page {i}".encode()) for i in range(1, 7)},
        },
        "page_count": 6,
        "python": "3.11.0",
        "reportlab": "4.0.0",
    }
    cost_manifest: Body = {
        "schema": "p611-cost-index-export-v1",
        "inputs": {name: _identity(raw) for name, raw in costs.items()},
        "outputs": {"costs.csv": _identity(PAYLOADS[COSTS]), "index.md": _identity(b"index")},
        "python": "3.11.0",
    }
    if fault == "missing_page":
        del interval_manifest["outputs"]["06.svg"]
    elif fault == "changed_input":
        interval_manifest["inputs"][next(reversed(reports))]["sha256"] = "0" * 64
    elif fault == "wrong_member":
        cost_manifest["outputs"]["costs.csv"] = _identity(b"y")
    elif fault == "boolean_count":
        cost_manifest["outputs"]["costs.csv"]["bytes"] = True
    bodies = {
        INTERVAL_MANIFEST: _encode(interval_manifest),
        COST_MANIFEST: _encode(cost_manifest),
        **PAYLOADS,
    }
    if fault == "duplicate_key":
        bodies[COST_MANIFEST] = b'{"python":"3.11.0",' + bodies[COST_MANIFEST][1:]
    monkeypatch.setattr(files, "PINS", {name: _pin(raw) for name, raw in bodies.items()})
    return bodies


def _ports(
    root: Path, monkeypatch: pytest.MonkeyPatch, bodies: dict[str, bytes]
) -> tuple[list[str], list[bytes]]:
    reads: list[str] = []
    decodes: list[bytes] = []
    decode = files._decode

    def read(path: Path, sizes: tuple[int, ...], consume: Callable[[bytes], None]) -> None:
        name = path.relative_to(root).as_posix()
        assert name in bodies and name not in reads
        assert sizes == (files.PINS[name][0],)
        raw = bodies[name]
        consume(raw[:1])
        if len(raw) > 1:
            consume(raw[1:])
        reads.append(name)

    def parse(raw: bytes) -> Body:
        assert Counter(reads) == Counter(list(bodies))
        assert raw in (bodies[INTERVAL_MANIFEST], bodies[COST_MANIFEST])
        decodes.append(raw)
        return decode(raw)

    monkeypatch.setattr(files, "_read_once", read)
    monkeypatch.setattr(files, "_decode", parse)
    return reads, decodes


@pytest.mark.parametrize("retain", [True, False])
def test_only_four_ports_and_both_manifests_checked_in_each_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retain: bool
) -> None:
    bodies = _invented(monkeypatch)
    reads, decodes = _ports(tmp_path, monkeypatch, bodies)
    assert files.verify(tmp_path, retain=retain) == (PAYLOADS if retain else {})
    assert Counter(reads) == Counter(list(bodies))
    assert Counter(decodes) == Counter([bodies[INTERVAL_MANIFEST], bodies[COST_MANIFEST]])


@pytest.mark.parametrize("path", [INTERVAL_MANIFEST, INTERVALS, COST_MANIFEST, COSTS])
def test_same_size_drift_in_any_member_blocks_both_decodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    bodies = _invented(monkeypatch)
    bodies[path] = b"!" + bodies[path][1:]
    reads, decodes = _ports(tmp_path, monkeypatch, bodies)
    with pytest.raises(files.VerificationError):
        files.verify(tmp_path, retain=True)
    assert path in reads
    assert decodes == []


@pytest.mark.parametrize(
    "fault", ["missing_page", "changed_input", "wrong_member", "boolean_count", "duplicate_key"]
)
def test_repinned_manifest_still_requires_the_publishers_exact_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    bodies = _invented(monkeypatch, fault)
    _, decodes = _ports(tmp_path, monkeypatch, bodies)
    with pytest.raises(files.VerificationError):
        files.verify(tmp_path, retain=False)
    target = INTERVAL_MANIFEST if fault in ("missing_page", "changed_input") else COST_MANIFEST
    assert bodies[target] in decodes
