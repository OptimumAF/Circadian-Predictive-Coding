"""Opaque invented streams only. No saved files, decoders or context readers."""

from collections.abc import Callable
from hashlib import sha256
from pathlib import Path

import pytest

from scripts import context_address_files as files

_ORIGINAL = "p611-confirmation-costs.json"
_REPEAT = "p611-confirmation-costs-repeat.json"
_COMPACT = "p611-confirmation-report-cost-input.json"
_NAMES = (_ORIGINAL, _REPEAT, _COMPACT)
_LIMIT = 64 * 1024
_Bodies = dict[str, bytes]


def _pin(body: bytes) -> tuple[int, str]:
    return len(body), sha256(body).hexdigest()


def test_bound_paths_and_original_issue_identities() -> None:
    # Independent literals from docs/p611-confirmation-cost-join.md and docs/cost-index.md.
    full = (112_635_395, "214ce7ad00f61ca1aac8f85ad1381f50e9fc4235baeec59d7daf6043cc7d81dd")
    assert files.PINS == {
        _ORIGINAL: full,
        _REPEAT: full,
        _COMPACT: (1_608_771, "865112555b1323aeb873521053e51cc163b142ca82a6aa4a4d72aa08b01a3383"),
    }


@pytest.fixture
def bodies(monkeypatch: pytest.MonkeyPatch) -> _Bodies:
    # Split the same opaque full input across different, non-line-aligned cuts.
    full = b"\xff" + b"x" * _LIMIT + b"\x00\r\n"
    data = {_ORIGINAL: full, _REPEAT: full, _COMPACT: b"\x80private-compact\n"}
    monkeypatch.setattr(files, "PINS", {name: _pin(data[name]) for name in reversed(_NAMES)})
    return data


def _install(
    monkeypatch: pytest.MonkeyPatch, root: Path, bodies: _Bodies, *, late: bool = False
) -> list[str]:
    visits: list[str] = []

    def deliver(path: Path, sizes: tuple[int, ...], consume: Callable[[bytes], None]) -> None:
        name = path.name
        assert len(visits) < len(_NAMES)
        assert path == root / _NAMES[len(visits)]
        visits.append(name)
        body = bodies[name]
        assert sizes == (len(body),)
        first = _LIMIT if name == _ORIGINAL else 4
        consume(body[:first])
        consume(body[first:])
        if late and name == _COMPACT:
            # The content matched. A physical identity guard can still reject the close.
            raise OSError("private-ancestor-changed")

    monkeypatch.setattr(files, "_read_once", deliver)
    return visits


@pytest.mark.parametrize("retain", [True, False])
def test_one_read_per_slot_with_unaligned_repeat_chunks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bodies: _Bodies, retain: bool
) -> None:
    visits = _install(monkeypatch, tmp_path, bodies)
    full, compact = files.verify(tmp_path, retain=retain)
    assert tuple(visits) == _NAMES
    assert type(full) is bytearray and type(compact) is bytes
    if retain:
        assert full == bodies[_ORIGINAL] and compact == bodies[_COMPACT]
    else:
        assert not full and not compact


@pytest.mark.parametrize("retain", [True, False])
@pytest.mark.parametrize("name", _NAMES)
def test_same_size_substitution_refused_in_every_slot_and_pass(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bodies: _Bodies, name: str, retain: bool
) -> None:
    # Keep the original synthetic pins. Only the last byte of this physical stream drifts.
    bodies[name] = bodies[name][:-1] + b"!"
    visits = _install(monkeypatch, tmp_path, bodies)
    with pytest.raises(ValueError) as error:
        files.verify(tmp_path, retain=retain)
    assert visits == list(_NAMES[: _NAMES.index(name) + 1])
    assert "private-compact" not in str(error.value)


@pytest.mark.parametrize("fault", ["extra", "incompatible_repeat"])
def test_invalid_scope_or_pair_declaration_refuses_before_first_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bodies: _Bodies, fault: str
) -> None:
    if fault == "extra":
        monkeypatch.setitem(files.PINS, "../other.json", _pin(b"extra"))
    else:
        monkeypatch.setitem(files.PINS, _REPEAT, _pin(b"z" * len(bodies[_REPEAT])))
    visits = _install(monkeypatch, tmp_path, bodies)
    with pytest.raises(ValueError):
        files.verify(tmp_path, retain=True)
    assert not visits


def test_last_physical_refusal_blocks_handoff_after_complete_delivery(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bodies: _Bodies
) -> None:
    visits = _install(monkeypatch, tmp_path, bodies, late=True)
    with pytest.raises(ValueError) as error:
        files.verify(tmp_path, retain=False)
    assert tuple(visits) == _NAMES
    assert "private-ancestor-changed" not in str(error.value)
