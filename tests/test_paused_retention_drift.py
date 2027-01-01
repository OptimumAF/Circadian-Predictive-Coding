"""A fresh paused observation must still match its independent retained pair."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
from paused_retention_fixture import literal, options

from src.adapters import paused_retention_check as check


def _refuse(monkeypatch, original, observed):
    ports = options(original)
    capture = Mock(return_value=observed)
    monkeypatch.setattr(check, "capture_managed_paused_records", capture)
    with pytest.raises(ValueError):
        check.require_current_paused_retention(**ports)
    capture.assert_called_once()


def test_retained_object_cannot_witness_its_own_reobservation(monkeypatch):
    original = literal()
    _refuse(monkeypatch, original, original)


@pytest.mark.parametrize(
    "change",
    [
        {"admitted_updates": 2},
        {"admitted_updates": 4},
        {"deferrals": (("paused", 3),)},
    ],
)
def test_idle_gate_cannot_erase_or_add_charges(monkeypatch, change):
    original = literal()
    assert original.sharing.admitted_updates == 3
    assert original.sharing.deferrals == (("paused", 2),)
    observed = replace(original, sharing=replace(original.sharing, **change))
    _refuse(monkeypatch, original, observed)


@pytest.mark.parametrize("permission", ["training", "replay"])
def test_each_permission_must_survive_for_the_same_declaration(monkeypatch, permission):
    original = literal()
    metadata = original.records.metadata
    life = metadata.lifecycle
    (item,) = life.owner.catalog
    changed = replace(item, consent=replace(item.consent, **{permission: False}))
    owner = replace(life.owner, catalog=(changed,))
    current = replace(metadata, lifecycle=replace(life, owner=owner))
    observed = replace(original, records=replace(original.records, metadata=current))
    _refuse(monkeypatch, original, observed)


@pytest.mark.parametrize("change", [{"admitted_bytes": 17}, {"last_tick": 3}])
def test_unexpired_history_cannot_drift_under_the_same_authorities(monkeypatch, change):
    original = literal()
    metadata = original.records.metadata
    life = metadata.lifecycle
    # Both last ticks precede the first expiry. Neither a different high-water
    # mark nor another valid debit is the independently retained observation.
    assert life.lifecycle.admitted_bytes == 16 and life.lifecycle.last_tick == 4
    changed = replace(life.lifecycle, **change)
    current = replace(metadata, lifecycle=replace(life, lifecycle=changed))
    observed = replace(original, records=replace(original.records, metadata=current))
    _refuse(monkeypatch, original, observed)
