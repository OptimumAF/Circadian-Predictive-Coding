"""Twelve invented receipt paths under private temporary roots. No historical inputs."""

from hashlib import sha256
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from scripts import p67_receipt_files as files

PREFIX = "artifacts/runs/"
FAMILIES = ("p67-confirmation-train", "p67-confirmation-scored")
NAMES = {
    f"{PREFIX}{family}{suffix}/{family[4:]}.{role}.json": (family, attempt, role)
    for family in FAMILIES
    for attempt, suffix in (("repeat", "-repeat"), ("original", ""))
    for role in ("audit", "request", "result")
}
ROLES = {
    "audit": "saved_audit_with_possible_upstream_assertions",
    "request": "saved_request_declaration",
    "result": "saved_result_or_observation",
}
LAST_RESULT = next(reversed(NAMES))
FIRST_AUDIT = next(iter(NAMES))
Bodies = dict[str, bytes]
Plan = dict[str, tuple[int, str]]


def _bodies() -> Bodies:
    entries = {}
    for name, (family, attempt, role) in NAMES.items():
        if role == "result":
            # Byte-identical repeats, deliberately invalid as JSON and UTF-8.
            entries[name] = b"\x00\xff{" + family.encode()
        else:
            entries[name] = f'{{"process":"{family}/{attempt}/{role}"}}'.encode()
    # The two UTF-8 bytes of the marker straddle a 64 KiB read boundary.
    entries[FIRST_AUDIT] = b" " * 65_528 + '{"id":"±"}\r\n'.encode()
    return entries


def _plan(bodies: Bodies, monkeypatch) -> Plan:
    monkeypatch.setattr(files, "MAX_BYTES", sum(map(len, bodies.values())))
    return {name: (len(raw), sha256(raw).hexdigest()) for name, raw in bodies.items()}


def _register(pins: Plan) -> dict[str, Any]:
    publications = [
        {
            "id": family,
            "original_paths": [name for name, owner in NAMES.items() if owner[0] == family],
            "prefixes": [f"{PREFIX}{family}/", f"{PREFIX}{family}-repeat/"],
        }
        for family in FAMILIES
    ]
    records = []
    for name, (family, _, role) in NAMES.items():
        count, digest = pins[name]
        identity = {"byte_count": count, "sha256": digest}
        saved = {
            "path": name,
            "origin_kind": ROLES[role],
            "identity": identity.copy(),
            "analysis_key": digest,
        }
        records.append(
            dict(
                path=name,
                identity=identity,
                publication_ids=[family],
                original_saved_metadata=saved,
            )
        )
    return {"publications": publications, "records": records}


def test_admit_exact_six_roles_per_family_and_preserve_both_locations(monkeypatch) -> None:
    assert tuple(files.FAMILIES) == FAMILIES
    assert tuple(files.MEMBERS.items()) == tuple(NAMES.items())
    assert files.MAX_BYTES == 274_042_179
    assert files.MAX_FILE_BYTES == 134_554_378
    assert files.MAX_RECEIPT_BYTES == 1_039_853
    pins = _plan(_bodies(), monkeypatch)
    assert list(files._registered_plan(_register(pins)).items()) == list(pins.items())


def test_refuse_result_declared_as_process_receipt(monkeypatch) -> None:
    ledger = _register(_plan(_bodies(), monkeypatch))
    ledger["records"][-1]["original_saved_metadata"]["origin_kind"] = ROLES["audit"]
    with pytest.raises(ValueError):
        files._registered_plan(ledger)


@pytest.mark.parametrize("role", ["result", "audit"])
def test_distinguish_repeated_output_from_separate_process_receipts(
    tmp_path: Path, monkeypatch, role: str
) -> None:
    bodies = _bodies()
    original = PREFIX + "p67-confirmation-scored/confirmation-scored." + role + ".json"
    repeat = original.replace("-scored/", "-scored-repeat/")
    bodies[repeat] = b"other result" if role == "result" else bodies[original]
    pins = _plan(bodies, monkeypatch)
    read = Mock(side_effect=AssertionError("files opened before identity admission"))
    monkeypatch.setattr(files, "_read_once", read)
    with pytest.raises(ValueError):
        files.verify(tmp_path, pins, retain=True)
    read.assert_not_called()


def _write(root: Path, bodies: Bodies) -> None:
    for name, raw in bodies.items():
        path = root / name.removeprefix(PREFIX)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)


@pytest.mark.parametrize("retain", [True, False])
def test_only_eight_receipts_can_be_decoded_after_the_last_verified_read(
    tmp_path: Path, monkeypatch, retain: bool
) -> None:
    bodies = _bodies()
    _write(tmp_path, bodies)
    pins = _plan(bodies, monkeypatch)
    read_once = files._read_once
    decode = files._decode
    finished: list[Path] = []
    decoded: list[bytes] = []

    def read(path, sizes, consume):
        def bounded(chunk):
            assert 0 < len(chunk) <= 64 * 1024
            consume(chunk)

        read_once(path, sizes, bounded)
        finished.append(path)

    def after_all(raw):
        assert len(finished) == 12
        decoded.append(bytes(raw))
        return decode(raw)

    monkeypatch.setattr(files, "_read_once", read)
    monkeypatch.setattr(files, "_decode", after_all)
    observed = files.verify(tmp_path, pins, retain=retain)
    assert finished == [tmp_path / name.removeprefix(PREFIX) for name in NAMES]
    expected = {
        name: {"process": f"{family}/{attempt}/{role}"}
        for name, (family, attempt, role) in NAMES.items()
        if role != "result"
    }
    expected[FIRST_AUDIT] = {"id": "±"}
    assert observed == (expected if retain else {})
    assert sorted(decoded) == (sorted(bodies[name] for name in expected) if retain else [])


@pytest.mark.parametrize("damage", ["same_size", "directory"])
def test_last_result_refusal_precedes_all_decodes(tmp_path: Path, monkeypatch, damage: str) -> None:
    bodies = _bodies()
    pins = _plan(bodies, monkeypatch)
    last = tmp_path / LAST_RESULT.removeprefix(PREFIX)
    if damage == "same_size":
        bodies[LAST_RESULT] = b"!" + bodies[LAST_RESULT][1:]
    else:
        del bodies[LAST_RESULT]
        last.mkdir(parents=True)
    _write(tmp_path, bodies)
    decode = Mock(side_effect=AssertionError("unverified request decoded"))
    monkeypatch.setattr(files, "_decode", decode)
    with pytest.raises(ValueError) as error:
        files.verify(tmp_path, pins, retain=True)
    assert str(tmp_path) not in str(error.value)
    decode.assert_not_called()


@pytest.mark.parametrize(
    "malformed",
    [
        b'{"inner":{"x":1,"\\u0078":2}}',
        b'{"nested":[1e999]}',
        b'{"nested":["\\ud800"]}',
        b'[{"request":true}]',
    ],
)
def test_correct_pins_cannot_admit_ambiguous_or_non_object_receipts(
    tmp_path: Path, monkeypatch, malformed: bytes
) -> None:
    bodies = _bodies()
    bodies[FIRST_AUDIT] = malformed
    _write(tmp_path, bodies)
    with pytest.raises(ValueError):
        files.verify(tmp_path, _plan(bodies, monkeypatch), retain=True)
