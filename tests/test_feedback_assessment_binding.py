"""Small ledgers cannot authorize full-size assessments or renew a raised guard."""

from dataclasses import replace

import pytest
from feedback_assessment_fixtures import make_assessed
from guarded_cycle_fixtures import ORIGIN
from test_feedback_guard_prefix import prefix as prefix

from scripts import feedback_guard_prefix as ledger

_PRODUCTION_ROWS = ledger.FULL_ROWS


def test_full_schedule_requires_the_full_restoration_charge(monkeypatch, prefix):
    assert _PRODUCTION_ROWS == 4096
    monkeypatch.setattr(ledger, "FULL_ROWS", _PRODUCTION_ROWS)
    with pytest.raises(ValueError, match="geometry"):
        ledger.checked_prefix(8, prefix, origin_ns=ORIGIN)
    paid = replace(prefix.restoration, charged_rows=32768, charged_bytes=786432)
    tick, _ = ledger.checked_prefix(8, replace(prefix, restoration=paid), origin_ns=ORIGIN)
    assert tick == 176


def test_first_observation_must_be_due_relative_to_the_supplied_origin(prefix):
    with pytest.raises(ValueError, match="early"):
        ledger.checked_prefix(8, prefix, origin_ns=ORIGIN + 1)


def test_callback_cannot_claim_an_abandoned_guard_slot(monkeypatch):
    scene = make_assessed(monkeypatch)

    def stop(number):
        assert scene.lane.cycle.assessing(number)
        raise LookupError("abandoned")

    scene.lane.guard = stop
    with pytest.raises(LookupError, match="abandoned"):
        scene.run_prefix(8)
    assert scene.lane.cycle.guards.attempted == 1
    assert scene.lane.cycle.guards.returned == 0
    with pytest.raises(RuntimeError, match="live guard"):
        scene.assessment(8)
    assert scene.assessment.attempted == scene.assessment.returned == 0
    assert not scene.assessment.reports
