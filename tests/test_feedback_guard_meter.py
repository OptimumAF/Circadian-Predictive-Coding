"""Ten direct guard controls. Only literal decisions and scripted nanosecond readings."""

from dataclasses import FrozenInstanceError
from unittest.mock import Mock, call

import pytest

from scripts.feedback_guard_meter import GuardMeter, GuardWork


EMPTY = GuardWork(0, 0, (), (), None)


def _spent(meter: GuardMeter, expected: GuardWork) -> None:
    """A fresh start cannot renew a spent owner."""
    assert meter.work == expected
    with pytest.raises(RuntimeError):
        meter.evaluate(8)
    assert meter.work == expected


@pytest.mark.parametrize(("bad", "value"), [("guard", None), ("check", 1)])
def test_invalid_port_is_refused_before_any_callback(bad, value):
    guard = Mock()
    check = Mock()
    with pytest.raises(ValueError):
        GuardMeter(value if bad == "guard" else guard, value if bad == "check" else check)
    guard.assert_not_called()
    check.assert_not_called()


def test_receipts_follow_callback_order_and_do_not_authorize_early_acceptance():
    entries = iter(
        [
            (8, GuardWork(1, 0, (), (), None)),
            (16, GuardWork(2, 1, (True,), (10,), None)),
        ]
    )

    def decide(number):
        assert (number, meter.work) == next(entries)
        return number == 8

    def check():
        work = meter.work
        assert work.attempted == work.returned == len(work.verdicts)
        assert work.verdicts == (True, False)[: work.returned]
        assert work.checked_ns == (10,) * (work.returned - 1)
        assert work.recommendation is None
        return 10

    meter = GuardMeter(decide, check)
    assert meter.work == EMPTY
    meter.evaluate(8)
    first = meter.work
    with pytest.raises(FrozenInstanceError):
        setattr(first, "attempted", 0)
    meter.evaluate(16)
    assert first == GuardWork(1, 1, (True,), (10,), None)
    assert meter.work == GuardWork(2, 2, (True, False), (10, 10), None)


@pytest.mark.parametrize("number", [16, 8.0], ids=["skipped-first", "float-alias"])
def test_invalid_packet_consumes_owner_before_dispatch(number):
    guard = Mock(return_value=True)
    check = Mock(return_value=5)
    meter = GuardMeter(guard, check)
    with pytest.raises(ValueError):
        meter.evaluate(number)
    _spent(meter, EMPTY)
    guard.assert_not_called()
    check.assert_not_called()


def test_truthy_integer_return_is_paid_but_never_becomes_a_decision():
    guard = Mock(side_effect=[False, 1])
    check = Mock(return_value=7)
    meter = GuardMeter(guard, check)
    meter.evaluate(8)
    with pytest.raises(ValueError):
        meter.evaluate(16)
    _spent(meter, GuardWork(2, 2, (False,), (7,), None))
    assert guard.call_args_list == [call(8), call(16)]
    check.assert_called_once_with()


def test_raising_callback_keeps_its_attempt_and_original_exception():
    fault = LookupError("invented refusal")
    guard = Mock(side_effect=fault)
    check = Mock()
    meter = GuardMeter(guard, check)
    with pytest.raises(LookupError) as raised:
        meter.evaluate(8)
    assert raised.value is fault
    _spent(meter, GuardWork(1, 0, (), (), None))
    guard.assert_called_once_with(8)
    check.assert_not_called()


@pytest.mark.parametrize("stamp", [True, 0], ids=["boolean-alias", "backwards"])
def test_bad_return_clock_keeps_the_verdict_without_a_second_stamp(stamp):
    guard = Mock(side_effect=[True, False])
    check = Mock(side_effect=[1, stamp])
    meter = GuardMeter(guard, check)
    meter.evaluate(8)
    with pytest.raises(ValueError):
        meter.evaluate(16)
    _spent(meter, GuardWork(2, 2, (True, False), (1,), None))
    assert guard.call_args_list == [call(8), call(16)]
    assert check.call_count == 2


def test_catching_nested_entry_cannot_reopen_the_outer_decision():
    def reenter(number):
        assert number == 8
        with pytest.raises(RuntimeError):
            meter.evaluate(16)
        return True

    check = Mock()
    meter = GuardMeter(reenter, check)
    with pytest.raises(RuntimeError):
        meter.evaluate(8)
    _spent(meter, GuardWork(1, 1, (True,), (), None))
    check.assert_not_called()
