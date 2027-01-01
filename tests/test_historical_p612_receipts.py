"""Check projection boundaries with invented JSON. Result content is never supplied."""

from hashlib import sha256
import json
from typing import Any
from unittest.mock import Mock

import pytest

from src.app import historical_p612_receipts as receipts

_Row = dict[str, Any]
_Pins = dict[str, tuple[int, str]]
_Bodies = dict[str, bytes]
_PRIVATE = "invented_private_command"
# Literal public positions from the report inventory, original then repeat.
# No worker may infer the attempt from alphabetical order.
_ENTRIES = (
    ("derived-confirmation-findings", "original", 82, 81, 88, 78, 79, 1.125),
    ("derived-confirmation-findings", "repeat", 85, 84, 88, 78, 79, 2.125),
    ("derived-development-findings", "original", 102, 103, 89, 94, 91, 3.25),
    ("derived-development-findings", "repeat", 96, 97, 89, 94, 91, 4.25),
    ("derived-confirmation-activity", "original", 76, 77, 65, 68, 66, 5.125),
    ("derived-confirmation-activity", "repeat", 70, 71, 65, 68, 66, 6.125),
)
_OUTPUTS = {81: "a", 84: "a", 97: "b", 103: "b", 71: "c", 77: "c"}
_OPERATIONS = {
    82: ("elapsed_seconds", "budget_seconds", 120),
    85: ("elapsed_seconds", "budget_seconds", 120),
    102: ("validation_elapsed_seconds", "hard_operation_budget_seconds", 120),
    96: ("validation_elapsed_seconds", "hard_operation_budget_seconds", 120),
    76: ("worker_elapsed_seconds", "hard_operation_budget_seconds", 180),
    70: ("worker_elapsed_seconds", "hard_operation_budget_seconds", 180),
}


def _pin(body: bytes) -> tuple[int, str]:
    return len(body), sha256(body).hexdigest()


def _name(position: int) -> str:
    return receipts.MEMBERS[position - 65]


def _fixture() -> tuple[_Pins, _Bodies]:
    records: dict[int, _Row] = {
        n: {"invented_row": n, "private": [_PRIVATE]} for n in range(65, 104) if n not in _OUTPUTS
    }
    for _, _, operation, _, _, _, _, seconds in _ENTRIES:
        clock, cap, budget = _OPERATIONS[operation]
        records[operation].update({clock: seconds, cap: budget})

    pins: _Pins = {}
    bodies: _Bodies = {}
    for n, name in enumerate(receipts.MEMBERS, start=65):
        if n in _OUTPUTS:
            pins[name] = (701, _OUTPUTS[n] * 64)
        else:
            raw = json.dumps(records[n], sort_keys=True).encode("utf-8") + b"\n"
            bodies[name] = raw
            pins[name] = _pin(raw)
    return pins, bodies


def test_six_public_workers_use_saved_links_in_attempt_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pins, bodies = _fixture()
    expected_ids = {
        n: {"byte_count": size, "sha256": digest}
        for n, (size, digest) in enumerate(pins.values(), start=65)
    }
    expected_records = {
        n: json.loads(bodies[_name(n)]) for n in range(65, 104) if n not in _OUTPUTS
    }
    assert len(expected_ids) == 39 and len(expected_records) == 33
    seam = Mock(return_value=None)
    monkeypatch.setattr(receipts, "verify_links", seam)
    rows = receipts.build_rows(pins.copy(), bodies.copy())
    seam.assert_called_once_with(expected_ids, expected_records)
    assert rows == [
        {
            "family": family,
            "attempt": attempt,
            "operation_row": operation,
            "result_row": result,
            "validation_row": validation,
            "acceptance_row": acceptance,
            "handoff_row": handoff,
            "worker_seconds": elapsed,
            "operation_sha256": pins[_name(operation)][1],
            "result_sha256": pins[_name(result)][1],
        }
        for family, attempt, operation, result, validation, acceptance, handoff, elapsed in _ENTRIES
    ]
    assert _PRIVATE not in json.dumps(rows, allow_nan=False)


def test_link_refusal_stops_the_projection_even_with_all_support_bytes_pinned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pins, bodies = _fixture()
    seam = Mock(side_effect=ValueError("invented inconsistent validation"))
    monkeypatch.setattr(receipts, "verify_links", seam)
    with pytest.raises(ValueError):
        receipts.build_rows(pins, bodies)
    seam.assert_called_once()


def _replace(pins: _Pins, bodies: _Bodies, n: int, raw: bytes) -> None:
    bodies[_name(n)] = raw
    pins[_name(n)] = _pin(raw)


@pytest.mark.parametrize(
    "fault",
    [
        "missing_preserved_failure",
        "result_body",
        "unbound_body",
        "different_result",
        "duplicate_operation",
        "duplicate_key",
        "nonfinite_nested",
        "boolean_clock",
        "at_limit",
        "substituted_budget",
    ],
)
def test_scope_pair_and_saved_worker_faults_refuse_even_with_inert_cross_links(
    monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    pins, bodies = _fixture()
    monkeypatch.setattr(receipts, "verify_links", Mock(return_value=None))
    if fault == "missing_preserved_failure":
        del bodies[_name(73)]
    elif fault == "result_body":
        _replace(pins, bodies, 84, b"{}")
    elif fault == "unbound_body":
        # A same-size edit keeps the registered length but loses byte identity.
        name = _name(89)
        bodies[name] = bodies[name].replace(b"invented_row", b"invented_key")
    elif fault == "different_result":
        pins[_name(97)] = (701, "f" * 64)
    elif fault == "duplicate_operation":
        _replace(pins, bodies, 85, bodies[_name(82)])
    elif fault == "duplicate_key":
        _replace(pins, bodies, 99, b'{"nested":{"flag":0,"flag":0}}')
    elif fault == "nonfinite_nested":
        _replace(pins, bodies, 72, b'{"checks":[1e1000]}')
    else:
        operation = {"boolean_clock": 70, "at_limit": 96, "substituted_budget": 85}[fault]
        record = json.loads(bodies[_name(operation)])
        if fault == "boolean_clock":
            record["worker_elapsed_seconds"] = True
        elif fault == "at_limit":
            record["validation_elapsed_seconds"] = 120
        else:
            record["budget_seconds"] = 180
        _replace(pins, bodies, operation, json.dumps(record).encode())
    with pytest.raises(ValueError):
        receipts.build_rows(pins, bodies)
