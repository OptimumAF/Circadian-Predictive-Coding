"""In-memory report support links. No register, archive or producer access."""

from hashlib import sha256
import json

import pytest

from src.app import historical_derived_reports as register
from src.app.historical_report_support import build_rows

_Plan = dict[str, tuple[int, str, str, str]]
_SELECTED = (
    *range(5),
    7,
    8,
    10,
    11,
    12,
    *range(16, 20),
    23,
    28,
    29,
    30,
    34,
    35,
    39,
    40,
    41,
    45,
    46,
    50,
    51,
    52,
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
_JOURNALS = (12, 16, 19, 23)


def _encode(record: object) -> bytes:
    return (json.dumps(record) + "\n").encode("ascii")


def _digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def _fixture(
    monkeypatch: pytest.MonkeyPatch,
    replacement: tuple[int, bytes] | None = None,
) -> tuple[_Plan, dict[int, bytes]]:
    bodies = {i: _encode({"invented": i}) for i in _SELECTED}
    # Three equally plausible targets include excluded timeout position 27.
    shared = b'{"unopened":true}'
    one = _digest(bodies[1])
    ambiguous = _digest(shared)
    ignored = _digest(bodies[2])
    bodies[0] = _encode(
        {
            ignored: [{"private": [ambiguous, one, one]}, None, True, 7],
            "unrelated": [ignored.upper(), "prefix" + ignored, ignored + " ", "PRIVATE_SENTINEL"],
        }
    )
    for i in _JOURNALS:
        bodies[i] = _encode({"link": ambiguous}) + _encode({"nested": [one, ambiguous]})
    bodies[12] = bodies[12].rstrip(b"\n")
    bodies[16] = bodies[16].replace(b"\n", b"\r\n")
    if replacement is not None:
        index, raw = replacement
        bodies[index] = raw

    pins: _Plan = {}
    for i in range(190):
        if i in (15, 22, 27):
            raw = shared
        else:
            raw = bodies.get(i, f"unopened {i}".encode("ascii"))
        journal = i in _JOURNALS
        name = f"artifacts/runs/invented-{i:03d}.json" + ("l" if journal else "")
        role = "saved_journal_assertions" if journal else "saved_result_or_observation"
        family = "derived-outcome-costs" if i < 28 else "derived-matrix"
        pins[name] = (len(raw), _digest(raw), family, role)
    members = [(name, pin[2], pin[3]) for name, pin in pins.items()]
    encoded = json.dumps(members, separators=(",", ":")).encode("ascii")
    monkeypatch.setattr(register, "_MEMBERS_SHA256", _digest(encoded))
    monkeypatch.setattr(register, "_PRIMARY", {})
    return pins, bodies


def test_whole_values_only_with_every_candidate_and_no_private_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pins, bodies = _fixture(monkeypatch)
    identities = list(pins.values())
    expected = [
        {
            "source_row": i,
            "family": identities[i][2],
            "source_sha256": _digest(bodies[i]),
            "documents": 2 if i in _JOURNALS else 1,
            "targets": ((1,), (15, 22, 27)) if i == 0 or i in _JOURNALS else (),
        }
        for i in _SELECTED
    ]
    assert build_rows(pins, bodies) == expected


@pytest.mark.parametrize(
    ("index", "raw"),
    [
        (0, b'{"nested":[{"same":1,"same":2}]}'),
        (1, b'{"value":NaN}'),
        (2, b'{"value":1e999}'),
        (3, b'{"value":"\xff"}'),
        (23, b"{}\n\n{}\n"),
        (12, b'{}\n{"nested":{"duplicate":0,"duplicate":1}}\n'),
        (16, b'{}\n{"invalid":-Infinity}\n'),
        (19, b'{}\n{"truncated":\n'),
    ],
)
def test_malformed_support_with_matching_identity_is_refused(
    index: int, raw: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    pins, bodies = _fixture(monkeypatch, (index, raw))
    with pytest.raises(ValueError):
        build_rows(pins, bodies)


@pytest.mark.parametrize("fault", ["missing", "timeout", "digest"])
def test_exact_support_set_and_admission(fault: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pins, bodies = _fixture(monkeypatch)
    if fault == "missing":
        del bodies[186]
    elif fault == "timeout":
        bodies[27] = b'{"unopened":true}'
    else:
        bodies[186] = bodies[186].replace(b"186", b"187")
    with pytest.raises(ValueError):
        build_rows(pins, bodies)
