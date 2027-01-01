"""Opaque in-memory byte controls for the twelve admitted presentation paths."""

from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest

import scripts.outcome_line_files as files

_Pins = dict[str, tuple[int, str]]
_ROOT = Path("invented-byte-port")
_PURE = "p610-outcome-cost-pure"
_V2 = "p610-outcome-costs-v2"
_MEMBERS = tuple(
    f"{directory}{suffix}/outcome-costs{extension}"
    for directory, extensions in (
        (_PURE, (".result.json", ".md")),
        (_V2, (".request.json", ".audit.json", ".result.json", ".md")),
    )
    for suffix in ("", "-repeat")
    for extension in extensions
)
_PREFIX = "artifacts/runs/"
_TIMEOUT = "p610-outcome-costs/outcome-costs.result.json"
_MARKS = {
    name: (
        (218_959, "4df6122951de6982976a74fa10ba7589fc6b967225fe4e413032cdde4dff1d9d")
        if name.startswith(_PURE)
        else (397_929, "9173df3cd6d0921baf699c890d03f88ca61ad46c44ebe6aa0468b7a3b51b4d12")
    )
    for name in _MEMBERS
    if name.endswith(".md")
}


def _body(name: str) -> bytes:
    if name.endswith(".result.json"):
        # Both equal copies need a second chunk, including on the discard pass.
        return b"\xff" * 65_536 + (b"P" if name.startswith(_PURE) else b"V")
    if name.endswith(".md"):
        return b"toy-pure\n" if name.startswith(_PURE) else b"other-v2\n"
    return b"\x00\xff" + name.encode("ascii")


def _pins() -> _Pins:
    pins = {}
    for name in _MEMBERS:
        raw = _body(name)
        pins[name] = len(raw), sha256(raw).hexdigest()
    return pins


def _register() -> dict[str, tuple[int, str, str, str]]:
    roles = {
        "request": "saved_request_declaration",
        "audit": "saved_audit_with_possible_upstream_assertions",
        "result": "saved_result_or_observation",
    }
    table = {}
    for name, (size, digest) in _pins().items():
        if name.endswith(".json"):
            role = roles[name.split(".")[-2]]
            table[_PREFIX + name] = size, digest, "derived-outcome-costs", role
    # An abandoned location can declare exactly the same identity as an accepted result.
    table[_PREFIX + _TIMEOUT] = table[_PREFIX + _MEMBERS[6]]
    return dict(sorted(table.items()))


def test_one_register_lookup_excludes_an_equal_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    lookup = Mock(return_value=_register())
    monkeypatch.setattr(files.derived_report_files, "plan", lookup)
    expected = _pins()
    expected.update(_MARKS)
    assert files.MEMBERS == _MEMBERS
    assert files.MARKDOWN == _MARKS
    assert files.MAX_BYTES == 160 * 1024**2
    assert files.MAX_FILE_BYTES == 40 * 1024**2
    assert list(files.plan().items()) == list(expected.items())
    lookup.assert_called_once_with()


@pytest.mark.parametrize("fault", ["only-timeout", "wrong-owner", "swapped-role", "pair-drift"])
def test_require_registered_original_and_repeat_even_with_a_decoy(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    source = _register()
    result = _PREFIX + _MEMBERS[6]
    if fault == "only-timeout":
        del source[result]
    elif fault == "wrong-owner":
        size, digest, _, role = source[result]
        source[result] = size, digest, "derived-retention-costs", role
    elif fault == "swapped-role":
        key = _PREFIX + _MEMBERS[9]
        source[key] = (*source[key][:3], "saved_request_declaration")
    else:
        key = _PREFIX + _MEMBERS[2]
        source[key] = (source[key][0], "c" * 64, *source[key][2:])
    lookup = Mock(return_value=source)
    monkeypatch.setattr(files.derived_report_files, "plan", lookup)
    with pytest.raises(ValueError):
        files.plan()
    lookup.assert_called_once_with()


def _port(monkeypatch: pytest.MonkeyPatch, fault: str = "") -> list[str]:
    visited: list[str] = []

    def read_once(path: Path, sizes: tuple[int, ...], consume: Callable[[bytes], None]) -> None:
        name = path.relative_to(_ROOT).as_posix()
        assert name in _MEMBERS
        visited.append(name)
        body = _body(name)
        assert sizes == (len(body),)
        if name == _MEMBERS[-1]:
            if fault == "drift":
                body = body[:-1] + b"!"
            elif fault == "io":
                raise OSError("opaque-invented-refusal")
        if fault == "oversize-block" and name == _MEMBERS[0]:
            consume(body)
        else:
            consume(body[:-1])
            consume(body[-1:])

    monkeypatch.setattr(files, "_read_once", read_once)
    return visited


def test_authenticated_paths_are_read_twice_but_only_six_bodies_survive_first_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    visited = _port(monkeypatch)
    pins = _pins()
    assert files.RETAINED == _MEMBERS[4:10]
    kept = files.verify(_ROOT, pins, retain=True)
    assert list(kept.items()) == [(name, _body(name)) for name in _MEMBERS[4:10]]
    assert all(type(value) is bytes for value in kept.values())
    assert visited == list(_MEMBERS)
    assert files.verify(_ROOT, pins, retain=False) == {}
    assert visited == list(_MEMBERS) * 2
    assert pins == _pins()


@pytest.mark.parametrize("fault", ["claim", "file-limit", "pass-limit"])
def test_refuse_before_first_read(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    visited = _port(monkeypatch)
    pins = _pins()
    if fault == "claim":
        pins["p610-outcome-costs-v2-repeat/outcome-costs.claim.json"] = pins.pop(_MEMBERS[-1])
    elif fault == "file-limit":
        for name in (_MEMBERS[0], _MEMBERS[2]):
            pins[name] = 40 * 1024**2 + 1, pins[name][1]
    else:
        # Four individual results exactly at the per-file cap leave no room for receipts.
        for name in _MEMBERS:
            if name.endswith(".result.json"):
                pins[name] = 40 * 1024**2, pins[name][1]
    with pytest.raises(ValueError):
        files.verify(_ROOT, pins, retain=True)
    assert visited == []


@pytest.mark.parametrize("fault", ["oversize-block", "drift", "io"])
def test_discard_pass_still_checks_blocks_and_final_repeat_markdown(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    visited = _port(monkeypatch, fault)
    with pytest.raises(ValueError) as error:
        files.verify(_ROOT, _pins(), retain=False)
    assert "opaque-invented-refusal" not in str(error.value)
    assert visited == list(_MEMBERS[:1] if fault == "oversize-block" else _MEMBERS)
