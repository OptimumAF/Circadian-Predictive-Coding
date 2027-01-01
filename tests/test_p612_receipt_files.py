"""Public register shape, invented identities and an inert callback for the saved byte port."""

from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest

import scripts.p612_receipt_files as files

_Pins = dict[str, tuple[int, str]]
_ROOT = Path("imaginary-receipt-port")
_PREFIX = "artifacts/runs/"
# Frozen register positions 65 through 103. Each nested operation, preserved
# failure and first source snapshot needs its own address in both passes.
_GROUPS = {
    "confirmation-activity": {
        "-actual-validation.json": 4_790,
        "-handoff-validation.json": 36_138,
        "-new-checks.json": 1_160,
        "-original-b2a-acceptance-audit.json": 41_662,
        "-related-checks.json": 1_497,
        "-repeat.operation.json": 4_285,
        "-repeat.result.json": 36_742_525,
        "-source-dependency-failure.json": 640,
        "-source-preflight-failure.json": 768,
        "-source.json": 41_525,
        "-static-checks.json": 3_120,
        ".operation.json": 4_277,
        ".result.json": 36_742_525,
    },
    "confirmation-findings": {
        "-acceptance-audit.json": 42_744,
        "-handoff-validation.json": 31_530,
        "-new-checks.json": 1_382,
        "-pure/findings.result.json": 9_069_422,
        "-pure/operation.json": 3_059,
        "-related-checks.json": 2_059,
        "-repeat-pure/findings.result.json": 9_069_422,
        "-repeat-pure/operation.json": 3_059,
        "-source.json": 36_756,
        "-static-checks.json": 3_141,
        "-validation.json": 11_566,
    },
    "development-findings": {
        "-actual-validation.json": 3_806,
        "-attempt-v1-source/src/config/p612_development_inputs.json": 5_714,
        "-handoff-validation.json": 49_827,
        "-new-checks-v2.json": 1_276,
        "-new-checks.json": 2_770,
        "-original-b1-acceptance-audit.json": 118_250,
        "-related-checks-v2.json": 2_699,
        "-repeat.operation.json": 39_577,
        "-repeat.result.json": 43_831_409,
        "-source-v2.json": 58_368,
        "-source.json": 54_911,
        "-static-checks-v2.json": 3_355,
        "-static-checks.json": 3_956,
        ".operation.json": 39_569,
        ".result.json": 43_831_409,
    },
}
_SIZES = {
    f"p612-{family}{tail}": size
    for family, records in _GROUPS.items()
    for tail, size in records.items()
}
_NAMES = tuple(_SIZES)
_REPORTS = {_NAMES[i - 65] for i in (71, 77, 81, 84, 97, 103)}
_READS = tuple(name for name in _NAMES if name not in _REPORTS)


def _pins() -> _Pins:
    pins = {}
    for name, size in _SIZES.items():
        label = name.replace("-repeat", "") if name in _REPORTS else name
        pins[name] = size, sha256(label.encode()).hexdigest()
    return pins


def _source() -> dict[str, tuple[int, str, str, str]]:
    register = {}
    for name, (size, digest) in _pins().items():
        family = next(family for family in _GROUPS if name.startswith(f"p612-{family}"))
        role = (
            "saved_audit_with_possible_upstream_assertions"
            if name.endswith("-acceptance-audit.json")
            else "saved_result_or_observation"
        )
        register[_PREFIX + name] = size, digest, "derived-" + family, role
    return register


def test_resolve_registered_order_and_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    register = _source()
    register[_PREFIX + "p612-complete-findings.result.json"] = register[_PREFIX + _NAMES[-1]]
    lookup = Mock(return_value=register)
    monkeypatch.setattr(files.derived_report_files, "plan", lookup)
    assert files.SIZES == _SIZES
    assert files.MEMBERS == _NAMES
    assert files.RETAINED == _READS
    assert len(_READS) == 33
    assert files.MAX_BYTES == sum(_SIZES[name] for name in _READS) == 659_236
    assert list(files.plan().items()) == list(_pins().items())
    lookup.assert_called_once_with()


@pytest.mark.parametrize("fault", ["missing", "owner", "role", "size", "repeat"])
def test_refuse_register_drift(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    register = _source()
    if fault == "missing":
        del register[_PREFIX + _NAMES[90 - 65]]
    elif fault == "owner":
        key = _PREFIX + _NAMES[96 - 65]
        size, digest, _, role = register[key]
        register[key] = size, digest, "derived-confirmation-findings", role
    elif fault == "role":
        key = _PREFIX + _NAMES[94 - 65]
        register[key] = (*register[key][:3], "saved_result_or_observation")
    elif fault == "size":
        key = _PREFIX + _NAMES[68 - 65]
        register[key] = (register[key][0] + 1, *register[key][1:])
    else:
        key = _PREFIX + _NAMES[84 - 65]
        register[key] = (register[key][0], "b" * 64, *register[key][2:])
    lookup = Mock(return_value=register)
    monkeypatch.setattr(files.derived_report_files, "plan", lookup)
    with pytest.raises(ValueError):
        files.plan()
    lookup.assert_called_once_with()


def _tiny(
    monkeypatch: pytest.MonkeyPatch, fault: str = ""
) -> tuple[_Pins, dict[str, bytes], list[str]]:
    # Leave all six result declarations in place. Never construct their bodies.
    samples = {name: b"\xff" + name.encode() for name in _READS}
    samples[_READS[0]] = b"X" * 65_536 + b"!"
    pins = _pins()
    for name, raw in samples.items():
        pins[name] = len(raw), sha256(raw).hexdigest()
    monkeypatch.setattr(files, "SIZES", {name: pin[0] for name, pin in pins.items()})
    monkeypatch.setattr(files, "MAX_BYTES", sum(map(len, samples.values())))
    seen: list[str] = []

    def port(path: Path, sizes: tuple[int, ...], consume: Callable[[bytes], None]) -> None:
        name = path.relative_to(_ROOT).as_posix()
        assert name not in _REPORTS
        seen.append(name)
        raw = samples[name]
        assert sizes == (len(raw),)
        if fault == "block":
            consume(raw)
            return
        if name == _READS[-1]:
            if fault == "drift":
                raw = raw[:-1] + b"!"
            elif fault == "io":
                raise OSError("opaque-invented-error")
        consume(raw[:-1])
        consume(raw[-1:])

    monkeypatch.setattr(files, "_read_once", port)
    return pins, samples, seen


def test_both_passes_exclude_all_primary_bodies(monkeypatch: pytest.MonkeyPatch) -> None:
    pins, samples, seen = _tiny(monkeypatch)
    before = pins.copy()
    saved = files.verify(_ROOT, pins, retain=True)
    assert list(saved.items()) == list(samples.items())
    assert all(type(value) is bytes for value in saved.values())
    assert seen == list(_READS)
    assert files.verify(_ROOT, pins, retain=False) == {}
    assert seen == list(_READS) * 2
    assert pins == before


@pytest.mark.parametrize("fault", ["substitution", "unopened-pin", "block", "drift", "io"])
def test_discard_refuses_before_io_or_at_the_affected_path(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    pins, _, seen = _tiny(monkeypatch, fault)
    if fault == "substitution":
        pins["../renamed.json"] = pins.pop(_READS[-1])
    elif fault == "unopened-pin":
        pins[_NAMES[-1]] = pins[_NAMES[-1]][0], "g" * 64
    with pytest.raises(ValueError) as error:
        files.verify(_ROOT, pins, retain=False)
    assert "opaque-invented-error" not in str(error.value)
    if fault in ("substitution", "unopened-pin"):
        assert seen == []
    elif fault == "block":
        assert seen == [_READS[0]]
    else:
        assert seen == list(_READS)
