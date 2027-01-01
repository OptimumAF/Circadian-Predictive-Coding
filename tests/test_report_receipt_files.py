"""Prospective byte-port controls with invented binary fragments and no filesystem access."""

from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest

import scripts.report_receipt_files as files

_Pins = dict[str, tuple[int, str]]
_Register = dict[str, tuple[int, str, str, str]]
_ROOT = Path("invented-runs-directory")
_PUBLICATIONS = {
    "p69-confirmation-matrix": "derived-matrix",
    "p610-resource-inventory": "derived-resources",
    "p610-retention-costs": "derived-retention-costs",
    "p611-confirmation-report": "derived-confirmation-report",
}
_MARKS = (
    (749_183, "8acd86ca2566b3b40e55fa5aa9bd30944162a720f6950e6a56472e03c3f742a0"),
    (2_359_993, "acaab45960dd448def9568a13aaa9a68d7000904973e50e9db771346e8b5b48b"),
    (329_301, "cc9ba656aba1f3166e6ffd7c13092f41a84ca25add927036b9c199156cac5afb"),
    (2_958_568, "c989df16853868e910bf99303470927d17c6f01ed86e5dd004d35692bf03fddc"),
)
_NAMES = tuple(
    f"{directory}{repeat}/{directory.split('-', 1)[1]}{suffix}"
    for directory in _PUBLICATIONS
    for repeat in ("", "-repeat")
    for suffix in (".request.json", ".audit.json", ".result.json", ".md")
)
_SMALL = (".request.json", ".audit.json")


def _body(name: str) -> bytes:
    # Equal saved results and documents remain physically distinct obligations.
    label = name if name.endswith(_SMALL) else name.replace("-repeat/", "/")
    return b"\xff\x00" + label.encode("ascii") + b"\r\n"


def _pins() -> _Pins:
    return {name: (len(_body(name)), sha256(_body(name)).hexdigest()) for name in _NAMES}


def _register() -> _Register:
    result: _Register = {}
    for name, (length, digest) in _pins().items():
        if name.endswith(".md"):
            continue
        directory = name.split("/")[0]
        family = _PUBLICATIONS[directory.removesuffix("-repeat")]
        role = "saved_result_or_observation"
        if name.endswith(".audit.json"):
            role = "saved_audit_with_possible_upstream_assertions"
        elif name.endswith(".request.json"):
            role = "saved_request_declaration"
        result["artifacts/runs/" + name] = length, digest, family, role
    return dict(sorted(result.items()))


def test_only_the_named_bundles_and_eight_guide_markdown_pins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _register()
    source["artifacts/runs/p69-confirmation-matrix-handoff.json"] = (
        5,
        "a" * 64,
        "derived-matrix",
        "saved_result_or_observation",
    )
    admission = Mock(return_value=source)
    monkeypatch.setattr(files.derived_report_files, "plan", admission)
    expected = _pins()
    guides = {name: _MARKS[index // 8] for index, name in enumerate(_NAMES) if name.endswith(".md")}
    assert files.MARKDOWN == guides
    assert files.MEMBERS == _NAMES
    assert files.MAX_BYTES == 100 * 1024**2
    assert files.MAX_FILE_BYTES == 18 * 1024**2
    assert files.MAX_RECEIPT_BYTES == 32 * 1024
    expected.update(guides)
    assert list(files.plan().items()) == list(expected.items())
    admission.assert_called_once_with()


@pytest.mark.parametrize("fault", ["missing", "owner", "repeat", "receipt-cap", "digest"])
def test_refuse_a_broken_registered_member(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    source = _register()
    key = "artifacts/runs/" + _NAMES[-2]
    length, digest, family, role = source[key]
    if fault == "missing":
        del source[key]
    elif fault == "owner":
        source[key] = length, digest, "derived-matrix", role
    elif fault == "repeat":
        source[key] = length, "b" * 64, family, role
    elif fault == "receipt-cap":
        audit = "artifacts/runs/" + _NAMES[1]
        source[audit] = (32_769, *source[audit][1:])
    else:
        source[key] = length, "F" * 64, family, role
    admission = Mock(return_value=source)
    monkeypatch.setattr(files.derived_report_files, "plan", admission)
    with pytest.raises(ValueError):
        files.plan()
    admission.assert_called_once_with()


def _port(monkeypatch: pytest.MonkeyPatch, fault: str = "") -> list[str]:
    calls: list[str] = []

    def read_once(path: Path, sizes: tuple[int, ...], consume: Callable[[bytes], None]) -> None:
        name = path.relative_to(_ROOT).as_posix()
        assert name in _NAMES
        calls.append(name)
        body = _body(name)
        assert sizes == (len(body),)
        if name == _NAMES[-1]:
            if fault == "drift":
                body = body[:-1] + b"!"
            elif fault == "empty":
                consume(b"")
            elif fault == "short":
                body = body[:-1]
            elif fault == "io":
                raise OSError("invented-sensitive-body")
        consume(body[:2])
        consume(body[2:])

    monkeypatch.setattr(files, "_read_once", read_once)
    return calls


def test_two_distinct_passes_keep_only_original_and_repeat_receipts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _port(monkeypatch)
    pins = _pins()
    saved = files.verify(_ROOT, pins, retain=True)
    assert list(saved.items()) == [(name, _body(name)) for name in _NAMES if name.endswith(_SMALL)]
    assert all(type(value) is bytes for value in saved.values())
    assert calls == list(_NAMES)
    assert files.verify(_ROOT, pins, retain=False) == {}
    assert calls == list(_NAMES) * 2
    assert pins == _pins()


def test_no_callbacks_for_substituted_relative_path(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _port(monkeypatch)
    pins = _pins()
    pins["../other.md"] = pins.pop(_NAMES[-1])
    with pytest.raises(ValueError):
        files.verify(_ROOT, pins, retain=False)
    assert calls == []


@pytest.mark.parametrize("fault", ["drift", "empty", "short", "io"])
def test_second_pass_streams_to_the_final_markdown_and_refuses_byte_faults(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    calls = _port(monkeypatch, fault)
    with pytest.raises(ValueError) as exc:
        files.verify(_ROOT, _pins(), retain=False)
    assert "invented-sensitive-body" not in str(exc.value)
    assert calls == list(_NAMES)
