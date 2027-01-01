"""Isolate the paused projection from live owners, gates and learners.

Use opaque identities at the two already validated internal boundaries.
These cases check the handoff and charges, not the validation of live inputs.
"""

from contextlib import contextmanager
from dataclasses import replace
from typing import cast

import pytest

from src.app import managed_sharing_observation as pause
from src.core.managed_lifecycle_state import AuthorityReference, LifecycleCaptureLimits
from src.core.managed_paused_capture import ManagedPausedCapture
from src.core.managed_record_state import ManagedRecordCapture, ManagedRecordMetadata
from src.core.resource_sharing import SharingLimits, SharingSnapshot


@pytest.fixture
def source(monkeypatch):
    limits = SharingLimits(1, 3, 1)
    view = SharingSnapshot(limits, 0, False, True, 2, (("paused", 4), ("work_quota", 1)))
    views = [view]
    marker = object()
    inputs = dict(
        owner=object(),
        lifecycle=object(),
        shared=object(),
        gate=object(),
        resource_available=object(),
        policy=limits,
        limits=LifecycleCaptureLimits(4, 37),
    )
    original = ManagedRecordCapture(
        cast(ManagedRecordMetadata, object()), (AuthorityReference("runtime.root", marker),)
    )
    holders = (object(),)
    events: list[str] = []

    @contextmanager
    def interval(owner, lifecycle, shared, gate, probe, policy, bounds):
        assert owner is inputs["owner"] and lifecycle is inputs["lifecycle"]
        assert shared is inputs["shared"] and gate is inputs["gate"]
        assert probe is inputs["resource_available"] and policy is limits
        assert bounds is inputs["limits"]
        events.append("enter")
        try:
            yield views[0], holders
        finally:
            events.append("exit")

    def capture(owner, lifecycle, retained, bounds):
        assert owner is inputs["owner"] and lifecycle is inputs["lifecycle"]
        assert retained is holders and events == ["enter"]
        assert bounds == LifecycleCaptureLimits(1, 37)
        events.append("capture")
        return original

    monkeypatch.setattr(pause, "_lease_managed_pause", interval)
    monkeypatch.setattr(pause, "_capture_managed_records_leased", capture)
    return inputs, views, original, events


def test_one_gate_two_reasons_leave_one_record_and_preserve_the_original_capture(source):
    inputs, views, original, events = source
    pair = pause.capture_managed_paused_records(**inputs)
    assert type(pair) is ManagedPausedCapture
    assert pair.sharing is views[0] and pair.records is original
    assert "AuthorityReference" not in repr(pair)
    assert events == ["enter", "capture", "exit"]


def test_diagnostic_exposes_only_the_detached_projection(source):
    inputs, views, original, events = source
    observed = pause.observe_managed_paused_records(**inputs)
    assert type(observed) is pause.ManagedPausedRecords
    assert vars(observed) == {"sharing": views[0], "records": original.metadata}
    assert events == ["enter", "capture", "exit"]


def test_no_room_for_records_or_oversized_gate_count_refuses_before_projection(source):
    inputs, views, _, events = source
    inputs["limits"] = LifecycleCaptureLimits(3, 37)
    with pytest.raises(ValueError, match="capacity"):
        pause.capture_managed_paused_records(**inputs)
    assert events == ["enter", "exit"]

    inputs["limits"] = LifecycleCaptureLimits(4, 37)
    views[0] = replace(views[0], deferrals=(("paused", 2**63),))
    with pytest.raises(ValueError, match="counters"):
        pause.capture_managed_paused_records(**inputs)
    assert events == ["enter", "exit", "enter", "exit"]


def test_record_refusal_exits_the_single_interval_without_retry(source, monkeypatch):
    inputs, _, _, events = source

    def reject(*args):
        assert events == ["enter"]
        events.append("refused")
        raise ValueError("record refusal")

    monkeypatch.setattr(pause, "_capture_managed_records_leased", reject)
    with pytest.raises(ValueError, match="record refusal"):
        pause.capture_managed_paused_records(**inputs)
    assert events == ["enter", "refused", "exit"]
