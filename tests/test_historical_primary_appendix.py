"""Literal public appendix controls. No study renderer or report files."""

from hashlib import sha256
from typing import Any

import pytest

from src.app import historical_primary_appendix as appendix

_Report = dict[str, Any]
_PRELUDE = "# Toy résumé\nΔ bounds".encode()
# Deliberately unsorted input and an inert fence inside a string. The only
# saved report here is this invented ASCII spelling, including its terminal LF.
_LITERAL = (
    b'{\n  "a": false,\n  "z": [\n    "\\u03b1",\n    "## Complete original report ```"\n  ]\n}\n'
)


def _report() -> _Report:
    return {"z": ["α", "## Complete original report ```"], "a": False}


def _body(monkeypatch: pytest.MonkeyPatch, body: bytes = _LITERAL) -> bytes:
    digest = sha256(body).hexdigest()
    size = len(body)
    monkeypatch.setattr(appendix, "REPORT_ID", {"sha256": digest, "byte_count": size})
    return (
        _PRELUDE
        + b"\n\n## Complete original report\n\n"
        + b"Pure reconstruction validates the entire stored declaration. It grants no fresh "
        + b"official-reader, current-source or original execution authority. Report identity: "
        + f'{{"byte_count": {size}, "sha256": "{digest}"}}.\n\n'.encode("ascii")
        + b"```json\n"
        + body
        + b"```\n"
    )


def test_utf8_byte_span_includes_report_lf_but_excludes_both_fences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _body(monkeypatch)
    report = _report()
    assert appendix.bind_appendix(raw, report) == {
        "offset": raw.index(b"```json\n") + 8,
        "line": 9,
        "length": len(_LITERAL),
        "sha256": sha256(_LITERAL).hexdigest(),
    }
    assert report == _report()


@pytest.mark.parametrize(
    ("old", "replacement"),
    [
        (b"Toy", b"\xff"),
        (b"# Toy", b"\xef\xbb\xbf# Toy"),
        (b"Toy", b"Toy\r"),
        (b"Toy", b"Toy\n\n## Complete original report"),
        (b"Toy", b"Toy\n\n```json"),
        (b"Report identity: ", b"Report identity:  "),
        (b"```json\n", b"```JSON\n"),
        (b"false", b"true "),
        (b"\n```\n", b"\n```\n\n"),
    ],
)
def test_refuse_damaged_or_ambiguous_frame(
    monkeypatch: pytest.MonkeyPatch, old: bytes, replacement: bytes
) -> None:
    raw = _body(monkeypatch)
    assert raw.count(old) == 1
    with pytest.raises(ValueError):
        appendix.bind_appendix(raw.replace(old, replacement), _report())


def test_saved_false_does_not_bind_integer_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    report = _report()
    report["a"] = 0
    with pytest.raises(ValueError):
        appendix.bind_appendix(_body(monkeypatch), report)


def test_resealed_equivalent_noncanonical_json_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _body(monkeypatch, _LITERAL.replace(b": false", b":false"))
    with pytest.raises(ValueError):
        appendix.bind_appendix(raw, _report())
