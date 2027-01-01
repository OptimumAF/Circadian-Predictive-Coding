"""A fake 190-path register and opaque chunks. The reader never touches a real directory."""

from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest

import scripts.report_support_files as files

_Plan = dict[str, tuple[int, str, str, str]]
_ROOT = Path("inert-register-port")
_TIMEOUT = {9, 24, 25, 26, 27}
_JOURNALS = {12, 16, 19, 23}
# Independent declaration from #1127. Keep the gap between 61 and 104 even
# though those paths would also be parts of the eleven-family register.
_ALLOWED = (
    *range(5),
    7,
    8,
    *range(10, 13),
    *range(16, 20),
    23,
    *range(28, 31),
    34,
    35,
    *range(39, 42),
    45,
    46,
    *range(50, 53),
    55,
    56,
    60,
    61,
    *range(104, 143),
    *range(145, 149),
    *range(151, 182),
    185,
    186,
)


def _body(i: int) -> bytes:
    # Two admissible paths share the same digest as excluded attempts and reports.
    if i in (0, 1, 9, 15, 22, 27):
        return b'{"opaque":"shared"}\n'
    if i == 186:
        return b"X" * 65_536 + b"!"
    return b"\xff" + f"toy-{i}".encode("ascii") + b"\r\n"


def _roster(names: list[str]) -> str:
    return sha256(("\n".join(names) + "\n").encode("ascii")).hexdigest()


@pytest.fixture
def tiny(monkeypatch: pytest.MonkeyPatch) -> _Plan:
    registry = files.derived_report_files
    locations = sorted(
        (f"{registry._PREFIXES[family]}-{i:03}", family)
        for family, count in registry.COUNTS.items()
        for i in range(count)
    )
    pins: _Plan = {}
    for i, (stem, family) in enumerate(locations):
        if i in _JOURNALS:
            role = "saved_journal_assertions"
        elif 159 <= i < 179:
            role = "saved_audit_with_possible_upstream_assertions"
        elif i >= 179:
            role = "saved_request_declaration"
        else:
            role = "saved_result_or_observation"
        name = stem + (".jsonl" if i in _JOURNALS else ".json")
        data = _body(i)
        pins[name] = len(data), sha256(data).hexdigest(), family, role
    assert list(pins) == sorted(pins)
    monkeypatch.setattr(registry, "MAX_BYTES", sum(pin[0] for pin in pins.values()))
    monkeypatch.setattr(files, "ROSTER_SHA256", _roster(list(pins)))
    monkeypatch.setattr(files, "MAX_BYTES", sum(list(pins.values())[i][0] for i in _ALLOWED))
    return pins


def _port(monkeypatch: pytest.MonkeyPatch, tiny: _Plan, fault: str = "") -> list[int]:
    positions = {name.removeprefix("artifacts/runs/"): i for i, name in enumerate(tiny)}
    calls: list[int] = []

    def read(path: Path, sizes: tuple[int, ...], consume: Callable[[bytes], None]) -> None:
        i = positions[path.relative_to(_ROOT).as_posix()]
        assert i not in _TIMEOUT and i in _ALLOWED
        calls.append(i)
        raw = _body(i)
        assert sizes == (len(raw),)
        if i == 186:
            if fault == "changed":
                raw = raw[:-1] + b"?"
            elif fault == "oversize":
                consume(raw)
                return
            elif fault == "short":
                consume(raw[:-1])
                return
            elif fault == "io":
                raise OSError("invented-private-context")
        consume(raw[:-1])
        consume(raw[-1:])

    monkeypatch.setattr(files, "_read_once", read)
    return calls


def test_only_the_declared_support_positions_are_authorized() -> None:
    assert files.POSITIONS == _ALLOWED
    assert len(_ALLOWED) == len(set(_ALLOWED)) == 108
    assert _TIMEOUT.isdisjoint(_ALLOWED)
    assert _JOURNALS <= set(_ALLOWED)
    assert files.MAX_BYTES == 3_853_934
    assert files.MAX_FILE_BYTES == 1_608_771


def test_read_each_named_position_twice_without_visiting_an_equal_timeout(
    tiny: _Plan, monkeypatch: pytest.MonkeyPatch
) -> None:
    lookup = Mock(return_value=tiny)
    monkeypatch.setattr(files.derived_report_files, "plan", lookup)
    calls = _port(monkeypatch, tiny)
    pins = files.plan()
    assert list(pins.items()) == list(tiny.items())
    saved = files.verify(_ROOT, pins, retain=True)
    assert tuple(saved) == _ALLOWED
    assert all(type(value) is bytes and value == _body(i) for i, value in saved.items())
    assert calls == list(_ALLOWED)
    assert files.verify(_ROOT, pins, retain=False) == {}
    assert calls == list(_ALLOWED) * 2
    lookup.assert_called_once_with()


@pytest.mark.parametrize("fault", ["missing", "reordered", "alias", "wrong-lines", "overflow"])
def test_fail_before_first_body_on_bad_membership_or_limit(
    tiny: _Plan, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    calls = _port(monkeypatch, tiny)
    pins = tiny.copy()
    names = list(pins)
    if fault == "missing":
        del pins[names[9]]
    elif fault == "reordered":
        pins[names[0]] = pins.pop(names[0])
    elif fault == "alias":
        # Another valid label has the same prefix and the very same pin.
        pins[names[0].replace(".json", "-copy.json")] = pins.pop(names[0])
        pins = dict(sorted(pins.items()))
    elif fault == "wrong-lines":
        pins[names[12][:-1]] = pins.pop(names[12])
        pins = dict(sorted(pins.items()))
        monkeypatch.setattr(files, "ROSTER_SHA256", _roster(list(pins)))
    else:
        monkeypatch.setattr(files, "MAX_FILE_BYTES", 65_536)
    with pytest.raises(ValueError):
        files.verify(_ROOT, pins, retain=True)
    assert calls == []


@pytest.mark.parametrize("fault", ["changed", "oversize", "short", "io"])
def test_discard_still_checks_the_last_support_address(
    tiny: _Plan, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    calls = _port(monkeypatch, tiny, fault)
    with pytest.raises(ValueError) as error:
        files.verify(_ROOT, tiny, retain=False)
    assert "invented-private-context" not in str(error.value)
    assert calls == list(_ALLOWED)


def test_enforce_selected_bytes_independently_of_register_total(
    tiny: _Plan, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _port(monkeypatch, tiny)
    monkeypatch.setattr(files, "MAX_BYTES", files.MAX_BYTES - 1)
    with pytest.raises(ValueError):
        files.verify(_ROOT, tiny, retain=False)
    assert calls == []
