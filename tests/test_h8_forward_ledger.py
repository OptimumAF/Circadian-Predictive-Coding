"""Prospective #882 accounting checks. No environment, fit or comparison run."""

from functools import partial
import json

import numpy as np
import pytest

from scripts import run_line_circuit_ablation as h8
from src.adapters.line_sensorimotor import Observation
from src.core.coupled_energy import Array


# One shared, single-use sequence per case covers the factory, guard and every
# fake port. A rejected request spends its slot. Another request fails closed.
_DEBITS: list[str] = []


class _Meter:
    def __init__(self, plan: tuple[str, ...]) -> None:
        if not 1 <= len(plan) <= 16:
            raise ValueError("invalid callback allowance")
        self.remaining = plan
        self.rows = 0
        self.debits: list[str] = []

    def claim(self, event: str) -> None:
        if len(_DEBITS) >= 12 or not self.remaining or self.remaining[0] != event:
            raise AssertionError(f"unexpected or exhausted request: {event}")
        self.remaining = self.remaining[1:]
        _DEBITS.append(event)
        self.debits.append(event)
        if event == "advance":
            if self.rows >= 4:
                raise AssertionError("logical row allowance exhausted")
            self.rows += 1


class _Port:
    def __init__(self, meter: _Meter) -> None:
        self.meter = meter

    def reset(self) -> Array:
        self.meter.claim("reset")
        return np.zeros(8)

    def advance(self, observation: Observation, state: Array) -> tuple[Array, Array]:
        self.meter.claim("advance")
        raise ArithmeticError("synthetic port failure")

    def receipt(self, weights: Array) -> h8.REPORT:
        self.meter.claim("receipt")
        return {"width": len(weights)}


def _guard(meter: _Meter, current: int | None) -> None:
    meter.claim("guard")
    h8._boundary(current, 12, 0.1)


def _open(meter: _Meter, *, admitted: bool = True, current: int | None = 10) -> h8._Tracked:
    meter.claim("constructor")
    if not admitted:
        raise PermissionError("constructor denied")
    return h8._Tracked(_Port(meter), h8._stats(), partial(_guard, meter, current))


def test_single_reset_return() -> None:
    meter = _Meter(("constructor", "guard", "reset"))
    port = _open(meter)
    assert port.reset().nbytes == 64
    assert port.stats["resets_requested"] == port.stats["resets_attempted"] == 1
    assert port.stats["resets_returned"] == 1
    assert meter.debits == ["constructor", "guard", "reset"] and meter.rows == 0


def test_single_transition_fault() -> None:
    meter = _Meter(("constructor", "guard", "advance"))
    port = _open(meter)
    with pytest.raises(ArithmeticError, match="synthetic port failure"):
        port.advance((0.0, 0.0, 0.0), np.zeros(8))
    assert port.stats["training_requests"] == port.stats["training_attempts"] == 1
    assert port.stats["training_returns"] == 0
    assert meter.debits == ["constructor", "guard", "advance"] and meter.rows == 1


def test_single_wiring_return() -> None:
    meter = _Meter(("constructor", "guard", "receipt"))
    port = _open(meter)
    assert port.receipt(np.zeros(5)) == {"width": 5}
    assert port.stats["receipts_requested"] == port.stats["receipts_attempted"] == 1
    assert port.stats["receipts_returned"] == 1
    assert meter.debits == ["constructor", "guard", "receipt"] and meter.rows == 0


def test_denied_factory_exhausts_its_one_request() -> None:
    meter = _Meter(("constructor",))
    with pytest.raises(PermissionError, match="constructor denied"):
        _open(meter, admitted=False)
    assert meter.debits == ["constructor"] and meter.rows == 0 and not meter.remaining


def test_unavailable_guard_precharges_one_request_without_dispatch() -> None:
    meter = _Meter(("constructor", "guard"))
    port = _open(meter, current=None)
    with pytest.raises(ValueError, match="unavailable"):
        port.advance((0.0, 0.0, 0.0), np.zeros(8))
    assert port.stats["training_requests"] == 1
    assert port.stats["training_attempts"] == port.stats["training_returns"] == 0
    assert meter.debits == ["constructor", "guard"] and meter.rows == 0


def test_current_rss_must_exist_even_with_a_valid_peak() -> None:
    h8._boundary(10, 12, 0.5)
    with pytest.raises(ValueError, match="unavailable"):
        h8._boundary(None, 12, 0.6)
    with pytest.raises(ValueError, match="exceeded"):
        h8._boundary(10, 268435457, 0.7)
    with pytest.raises(ValueError, match="wall"):
        h8._boundary(10, 12, float("nan"))


def test_unavailable_postcheck_removes_every_summary() -> None:
    report = h8._new_report({})
    report["comparisons"] = {"placement": {"both": 5}}
    report["arms"]["source"].update(summary={"wins": 1}, training_attempts=2)
    report["arms"]["age_one"]["summary"] = {"wins": 3}
    report["reason"] = "current process RSS unavailable"
    stored = json.loads(h8._bounded_receipt(report))
    assert stored["comparisons"] == {}
    assert all("summary" not in entry for entry in stored["arms"].values())
    assert stored["arms"]["source"]["training_attempts"] == 2
    assert stored["reason"] == "current process RSS unavailable"


def test_strict_encoding_failure_withdraws_a_complete_claim() -> None:
    report = h8._new_report({})
    report.update(status="complete", comparisons={"gain": {"both": 1}})
    report["arms"]["uniform"].update(
        summary={"wins": 1}, development=[{"score": float("inf")}], development_returns=3
    )
    stored = json.loads(h8._bounded_receipt(report))
    assert stored["status"] == "incomplete" and stored["comparisons"] == {}
    assert stored["arms"]["uniform"]["development_returns"] == 3
    assert "summary" not in stored["arms"]["uniform"]
    assert b"Infinity" not in h8._encode(stored)


def test_literal_cue_audit_rejects_a_sign_swap() -> None:
    trace: h8.REPORT = dict(
        case=(-1, -2, 7),
        public=[(-0.5, -1.0, 0.0)] + [(-0.5, 0.0, 0.0)] * 7,
        actions=[dict(score=0.0, preferred=0, action=0, position=-1.0, reward=1.0, terminal=True)],
        success=True,
        episode_return=1.0,
        termination="goal",
    )
    h8._check_path(trace)
    trace["public"] = [(-0.5, 1.0, 0.0)] + [(-0.5, 0.0, 0.0)] * 7
    with pytest.raises(ValueError, match="trajectory"):
        h8._check_path(trace)


def test_full_arithmetic_ledger_and_one_missing_return() -> None:
    """Metadata only. Each six-slot tuple encodes a count and one literal score."""
    report = h8._new_report({})
    report.update(teacher=[None] * 4, heads=dict.fromkeys(("p", "d", "g", "r", "u", "n")))
    report["work"].update(
        teacher_steps_attempted=8,
        teacher_steps_returned=8,
        fit_attempts=6,
        fits_returned=6,
        fit_rows_attempted=80,
        fit_rows_returned=80,
        development_circuit_ticks=2040,
        development_steps_attempted=720,
        development_steps_returned=720,
    )
    cases = (
        (-1, -2, 7),
        (-1, 2, 7),
        (1, -2, 7),
        (1, 2, 7),
        (-1, -2, 11),
        (-1, 2, 11),
        (1, -2, 11),
        (1, 2, 11),
        (-1, -2, 15),
        (-1, 2, 15),
        (1, -2, 15),
        (1, 2, 15),
    )
    for arm in report["arms"].values():
        arm.update(
            training_requests=46,
            training_attempts=46,
            training_returns=46,
            resets_requested=16,
            resets_attempted=16,
            resets_returned=16,
            receipts_requested=1,
            receipts_attempted=1,
            receipts_returned=1,
            labels_attempted=8,
            labels_returned=8,
            development_requests=204,
            development_attempts=204,
            development_returns=204,
            development=[
                dict(
                    case=case,
                    actions=({"score": 0.0}, None, None, None, None, None),
                    success=False,
                    termination="action_limit",
                    first_wrong=True,
                    forced_decisions=0,
                    extra_steps=6 - abs(case[0] - case[1]),
                )
                for case in cases
            ],
        )
    h8._aggregate(report)
    assert report["comparisons"] == dict.fromkeys(
        ("placement", "forward_age", "gain", "rate_location"),
        dict(first_only=0, second_only=0, both=0, neither=12),
    )
    assert json.loads(h8._encode(report))["work"]["development_steps_returned"] == 720
    report["arms"]["shadow"]["development_returns"] = 203
    with pytest.raises(ValueError, match="unbalanced arm work"):
        h8._aggregate(report)
    saved = json.loads(h8._bounded_receipt(report))
    assert saved["comparisons"] == {}
    assert saved["arms"]["shadow"]["development_returns"] == 203
    assert all("summary" not in arm for arm in saved["arms"].values())
