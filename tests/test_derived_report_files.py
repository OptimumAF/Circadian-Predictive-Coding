"""Only invented register entries and private temporary byte strings."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from scripts import derived_report_files as files

Plan = dict[str, tuple[int, str, str, str]]
BASE = "artifacts/runs/"
COUNTS = {
    "derived-matrix": 11,
    "derived-resources": 11,
    "derived-retention-costs": 11,
    "derived-outcome-costs": 28,
    "derived-cost-join": 5,
    "derived-confirmation-report": 10,
    "derived-confirmation-findings": 11,
    "derived-development-findings": 15,
    "derived-confirmation-activity": 13,
    "derived-pilot-variability": 41,
    "derived-precision-feasibility": 34,
}
TAGS = {
    "saved_result_or_observation": 155,
    "saved_audit_with_possible_upstream_assertions": 20,
    "saved_request_declaration": 11,
    "saved_journal_assertions": 4,
}


def _body(name: str) -> bytes:
    if name.endswith("/copy.json"):
        # Equal pins at two locations. The last octet needs a second chunk.
        return b"\xff" * 65_536 + b"\x00"
    return b"\xff\x00\r\n" + name.encode()


@pytest.fixture
def tiny(monkeypatch) -> Plan:
    names = sorted(
        (f"{files._PREFIXES[family]}/case_{i:02}.json", family)
        for family, count in COUNTS.items()
        for i in range(count)
    )
    pins = {}
    roles = Counter(TAGS).elements()
    for index, ((name, family), role) in enumerate(zip(names, roles, strict=True)):
        if index in (0, 1):
            name = name.replace(".json", "/copy.json")
        if role == "saved_journal_assertions":
            name += "l"
        body = _body(name)
        pins[name] = len(body), sha256(body).hexdigest(), family, role
    assert files.MAX_BYTES == 696_611_006
    monkeypatch.setattr(files, "MAX_BYTES", sum(pin[0] for pin in pins.values()))
    return pins


def _register(tiny: Plan) -> dict[str, Any]:
    publications = [
        dict(
            id=family,
            original_paths=[name for name, pin in tiny.items() if pin[2] == family],
            prefixes=[files._PREFIXES[family]],
        )
        for family in COUNTS
    ]
    records = []
    for name, (size, digest, family, role) in tiny.items():
        identity = {"byte_count": size, "sha256": digest}
        saved = dict(path=name, identity=identity.copy(), analysis_key=digest, origin_kind=role)
        records.append(
            dict(
                path=name,
                publication_ids=[family],
                identity=identity,
                original_saved_metadata=saved,
            )
        )
    return {"publications": publications, "records": records}


def test_preserve_register_locations_in_record_order_with_the_original_tag(tiny: Plan) -> None:
    assert tuple(files.FAMILIES) == tuple(COUNTS)
    assert files.COUNTS == COUNTS and files.ROLES == TAGS
    assert files.MAX_FILE_BYTES == 112_635_395
    records = files._registered_plan(_register(tiny))
    assert list(records.items()) == list(tiny.items())
    assert len(records) == 190 and len(set(records.values())) == 189


@pytest.mark.parametrize("fault", ["duplicate", "scope", "role", "nested", "extra"])
def test_refuse_a_broken_publication_to_record_binding(tiny: Plan, fault: str) -> None:
    register = _register(tiny)
    last = register["records"][-1]
    if fault == "duplicate":
        register["records"].append(last.copy())
    elif fault == "scope":
        last["publication_ids"] = ["derived-fixed-findings"]
    elif fault == "role":
        last["original_saved_metadata"]["origin_kind"] = "unknown"
    elif fault == "nested":
        last["original_saved_metadata"]["identity"]["sha256"] = "0" * 64
    elif fault == "extra":
        register["publications"][-1]["original_paths"].append(BASE + "extra.json")
    with pytest.raises(ValueError):
        files._registered_plan(register)


def _path(root: Path, name: str) -> Path:
    return root / name.removeprefix(BASE)


def _write(root: Path, tiny: Plan, *, directory: bool = False) -> None:
    for name in tiny:
        path = _path(root, name)
        if directory and name == next(reversed(tiny)):
            path.mkdir(parents=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(_body(name))


def test_verify_opaque_bytes_at_every_path_even_with_an_identical_copy(
    tmp_path: Path, tiny: Plan, monkeypatch
) -> None:
    _write(tmp_path, tiny)
    once = files._read_once
    seen: list[Path] = []

    def read(path, sizes, consume):
        seen.append(path)

        def bounded(chunk):
            assert 0 < len(chunk) <= 64 * 1024
            consume(chunk)

        once(path, sizes, bounded)

    monkeypatch.setattr(files, "_read_once", read)
    files.verify(tmp_path, tiny)
    assert seen == [_path(tmp_path, name) for name in tiny]


@pytest.mark.parametrize("fault", ["escape", "size", "role"])
def test_refuse_drift_before_first_read(
    tmp_path: Path, tiny: Plan, monkeypatch, fault: str
) -> None:
    name = next(reversed(tiny))
    size, digest, family, role = tiny[name]
    if fault == "escape":
        tiny[name.removesuffix(".jsonl") + "/../escape.jsonl"] = tiny.pop(name)
    elif fault == "size":
        tiny[name] = size + 1, digest, family, role
    elif fault == "role":
        tiny[name] = size, digest, family, "saved_result_or_observation"
    read = Mock(side_effect=AssertionError("opened an unadmitted path"))
    monkeypatch.setattr(files, "_read_once", read)
    with pytest.raises(ValueError):
        files.verify(tmp_path, tiny)
    read.assert_not_called()


@pytest.mark.parametrize("fault", ["directory", "changed_copy"])
def test_body_refusal_does_not_disclose_local_root(tmp_path: Path, tiny: Plan, fault: str) -> None:
    _write(tmp_path, tiny, directory=fault == "directory")
    if fault == "changed_copy":
        # Preserve the first location. Corrupt only the second without changing its size.
        second = _path(tmp_path, list(tiny)[1])
        with second.open("r+b") as stream:
            stream.seek(-1, 2)
            stream.write(b"!")
    with pytest.raises(ValueError) as error:
        files.verify(tmp_path, tiny)
    assert str(tmp_path) not in str(error.value)
