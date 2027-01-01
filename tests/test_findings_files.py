"""Invented register and private bytes only. No historical input or study reader."""

from hashlib import sha1, sha256
import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from scripts import findings_files as files

Plan = dict[str, tuple[int, str]]
PREFIX = "artifacts/runs/"
FIXED = "derived-fixed-findings"
CURRENT = "derived-current-findings"
FAILED = PREFIX + "p612-current-findings-actual-failure.json"
COPIES = {
    PREFIX + directory + "/findings.md"
    for directory in (
        "p612-complete-findings-v3-pure",
        "p612-complete-findings-v3-repeat-pure",
        "p612-complete-findings-current-v2",
        "p612-complete-findings-current-v2-repeat",
    )
}
# Split a multibyte character at the chunk boundary. Preserve the CRLF and missing final LF.
TEXT = b"x" * 65_535 + "±\r\nend".encode()
OPAQUE = b"\xff\x00{"


def _pin(body: bytes) -> tuple[int, str]:
    return len(body), sha256(body).hexdigest()


def test_original_scope_keeps_failure_and_four_accepted_markdown_locations() -> None:
    assert files.FAMILIES == (FIXED, CURRENT)
    assert list(files._MEMBERS.values()).count(FIXED) == 5
    assert list(files._MEMBERS.values()).count(CURRENT) == 33
    assert files._MEMBERS[FAILED] == CURRENT
    assert len(files.MARKDOWN_PATHS) == 4 and set(files.MARKDOWN_PATHS) == COPIES
    assert files.REGISTERED_BYTES == 1_617_769_106
    assert files.MAX_FILE_BYTES == 322_781_259
    assert files.MARKDOWN == (
        1_305_992,
        "5110e724a82452d7d7d53bb8ffd4f4ee654f9bc6e38be6b6a54812d2248dd8af",
    )
    assert files.TOTAL_BYTES == 1_622_993_074


def _body(name: str) -> bytes:
    if name in COPIES:
        return TEXT
    if name.endswith("/findings.result.json"):
        return OPAQUE
    return b"\x00\xff" + name.encode()


@pytest.fixture
def small(monkeypatch) -> Plan:
    records = {name: _pin(_body(name)) for name in files._MEMBERS}
    registered = sum(size for size, _ in records.values())
    monkeypatch.setattr(files, "RESULT", _pin(OPAQUE))
    monkeypatch.setattr(files, "MARKDOWN", _pin(TEXT))
    monkeypatch.setattr(files, "REGISTERED_BYTES", registered)
    monkeypatch.setattr(files, "TOTAL_BYTES", registered + 4 * len(TEXT))
    return {**records, **dict.fromkeys(files.MARKDOWN_PATHS, _pin(TEXT))}


def _ledger(small: Plan) -> dict[str, Any]:
    families = [
        {
            "id": family,
            "original_paths": [name for name, owner in files._MEMBERS.items() if family == owner],
            "prefixes": files._PREFIXES[family].copy(),
        }
        for family in files.FAMILIES
    ]
    entries = []
    for name, owner in files._MEMBERS.items():
        size, digest = small[name]
        identity = {"byte_count": size, "sha256": digest}
        saved = {
            "path": name,
            "origin_kind": files._kind(name),
            "identity": identity.copy(),
            "analysis_key": digest,
        }
        entries.append(
            dict(
                path=name, publication_ids=[owner], identity=identity, original_saved_metadata=saved
            )
        )
    return {"publications": families, "records": entries}


def test_bind_crlf_register_then_append_only_four_markdown_pins(
    tmp_path: Path, monkeypatch, small: Plan
) -> None:
    raw = json.dumps(_ledger(small), indent=2).encode() + b"\n"
    checkout = raw.replace(b"\n", b"\r\n")
    path = tmp_path / "invented.json"
    path.write_bytes(checkout)
    blob = sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
    monkeypatch.setattr(files, "REGISTER", path)
    monkeypatch.setattr(files, "REGISTER_BLOB", blob)
    monkeypatch.setattr(files, "_REGISTER_LF_BYTES", len(raw))
    monkeypatch.setattr(files, "_REGISTER_CRLF_BYTES", len(checkout))
    assert list(files.plan().items()) == list(small.items())


@pytest.mark.parametrize("fault", ["duplicate", "family", "nested_pin"])
def test_refuse_inconsistent_failed_attempt_metadata(small: Plan, fault: str) -> None:
    ledger = _ledger(small)
    record = next(row for row in ledger["records"] if row["path"] == FAILED)
    if fault == "duplicate":
        ledger["records"].append(record.copy())
    elif fault == "family":
        record["publication_ids"] = [FIXED]
    else:
        record["original_saved_metadata"]["identity"]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        files._registered_plan(ledger)


def _path(root: Path, name: str) -> Path:
    return root / name.removeprefix(PREFIX)


def _write(root: Path, small: Plan) -> None:
    for name in small:
        path = _path(root, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_body(name))


@pytest.mark.parametrize("retain", [True, False])
def test_each_pass_streams_every_member_and_preserves_literal_bytes(
    tmp_path: Path, small: Plan, monkeypatch, retain: bool
) -> None:
    _write(tmp_path, small)
    read_once = files._read_once
    seen = []

    def observe(path, sizes, consume):
        seen.append(path)

        def bounded(chunk):
            assert 0 < len(chunk) <= 64 * 1024
            consume(chunk)

        read_once(path, sizes, bounded)

    monkeypatch.setattr(files, "_read_once", observe)
    assert files.verify(tmp_path, small, retain=retain) == (TEXT if retain else b"")
    assert seen == [_path(tmp_path, name) for name in small]


@pytest.mark.parametrize("fault", ["substitution", "aggregate"])
def test_refuse_inconsistent_plan_before_open(tmp_path: Path, monkeypatch, small: Plan, fault: str):
    if fault == "substitution":
        small[PREFIX + "../elsewhere.json"] = small.pop(FAILED)
    else:
        size, digest = small[FAILED]
        small[FAILED] = size + 1, digest
    read = Mock(side_effect=AssertionError("body opened before admission"))
    monkeypatch.setattr(files, "_read_once", read)
    with pytest.raises(ValueError):
        files.verify(tmp_path, small, retain=True)
    read.assert_not_called()


@pytest.mark.parametrize("member", ["failure", "repeat", "directory"])
def test_refuse_damaged_or_nonphysical_member(tmp_path: Path, small: Plan, member: str) -> None:
    _write(tmp_path, small)
    name = files.MARKDOWN_PATHS[-1] if member == "repeat" else FAILED
    damaged = _path(tmp_path, name)
    if member == "directory":
        damaged.unlink()
        damaged.mkdir()
    else:
        with damaged.open("r+b") as stream:
            stream.write(b"!")
    with pytest.raises(ValueError) as error:
        files.verify(tmp_path, small, retain=member != "repeat")
    assert str(tmp_path) not in str(error.value)
