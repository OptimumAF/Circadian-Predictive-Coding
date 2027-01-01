"""A stopped or returning guard cannot lend its paid slot to a later evaluation."""

import pytest

from scripts import feedback_guard_meter as meter


def test_assessment_identity_expires_before_stamp_and_rejects_other_owners(monkeypatch):
    identity = 17
    monkeypatch.setattr(meter, "get_ident", lambda: identity)

    def guard(number):
        nonlocal identity
        assert slot.assessing(number)
        assert not slot.assessing(number + 8)
        assert not slot.assessing(float(number))
        identity += 1
        assert not slot.assessing(number)
        identity -= 1
        return True

    def check():
        assert not slot.assessing(8)
        return 1

    slot = meter.GuardMeter(guard, check)
    assert not slot.assessing(8)
    slot.evaluate(8)
    assert not slot.assessing(8)
    assert slot.work.checked_ns == (1,)


def test_raised_callback_leaves_attempt_without_live_slot():
    def guard(number):
        assert slot.assessing(number)
        raise LookupError("invented")

    slot = meter.GuardMeter(guard, lambda: 0)
    with pytest.raises(LookupError, match="invented"):
        slot.evaluate(8)
    assert slot.work == meter.GuardWork(attempted=1)
    assert not slot.assessing(8)


def test_nested_attempt_disables_assessment_even_inside_callback():
    def guard(number):
        assert slot.assessing(number)
        with pytest.raises(RuntimeError):
            slot.evaluate(16)
        assert not slot.assessing(number)
        return True

    slot = meter.GuardMeter(guard, lambda: 0)
    with pytest.raises(RuntimeError, match="reentered"):
        slot.evaluate(8)
    assert not slot.assessing(8)
    assert slot.work == meter.GuardWork(1, 1, (True,))
