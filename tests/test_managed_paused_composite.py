"""Six literal projection controls. The original live installation is outside this boundary."""

from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest

from src.app import managed_composite_capture as capture
from src.app import managed_sharing_observation as pause
from src.app.payload_ownership import PayloadOwnershipBusy
from src.app.resource_sharing import ServingPriorityGate
from src.core.managed_composite_state import CompositeCaptureLimits, SourceRecord
from src.core.managed_lifecycle_state import AuthorityReference, LifecycleCaptureLimits
from src.core.resource_sharing import SharingLimits


@pytest.fixture
def interval(monkeypatch):
    events: list[str] = []
    charges: list[int] = []
    copies: list[Any] = []
    record_pin = AuthorityReference("runtime.root", object())
    other_pin = AuthorityReference("composite.clock", object())
    gate = SimpleNamespace(
        _probing=0,
        _paused=True,
        _training=False,
        _serving=0,
        _checkpointing=False,
        _retention_hold=None,
        _limits=SharingLimits(1, 3, 1),
        _admitted=2,
        _deferrals={"paused": 7, "work_quota": 1},
    )
    bounded = LifecycleCaptureLimits(1, 41)

    def no_op(*args):
        pass

    life = SimpleNamespace(
        _registry=SimpleNamespace(_holders={}),
        _sharing=gate,
        _budget=SimpleNamespace(_before_final_leased=lambda _: events.append("budget")),
        _clock=object(),
        _sampler=None,
        _require_access_leased=no_op,
        _retained_bytes=lambda groups: 8,
    )
    runtime = SimpleNamespace(_read_consolidation_cursor=lambda: None)
    shared = SimpleNamespace(_runtime=runtime)
    owner = SimpleNamespace(_shared=shared)

    @contextmanager
    def lease(original, *, limits):
        assert original is owner and not events
        events.append("begin")
        try:
            yield life, (), charges.append
        finally:
            events.append("end")

    def witness(original, lifecycle, wrapper, locked, probe, policy):
        assert original is owner and lifecycle is life and wrapper is shared and locked is gate
        events.append("pause")
        return ServingPriorityGate._observe_paused_locked(cast(ServingPriorityGate, locked))

    @contextmanager
    def replay(original, groups, limits, *args):
        assert original is owner and groups == () and limits.records == bounded
        events.append("bind")
        try:
            yield lambda: events.append("check")
        finally:
            events.append("release")

    class Reader:
        authority = (other_pin,)

        def __init__(self, port, limits):
            assert limits.records == bounded

        def record(self, source, path):
            return SourceRecord(path, ())

        def refresh_observations(self, budget, clock):
            return SourceRecord("late", ()), SourceRecord("late", ())

    def preflight(state, limits):
        assert limits.records == bounded
        events.append("preflight")

    def copy_state(state, limits, memo):
        assert limits.records == bounded and charges == [8]
        assert memo.setdefault(0, gate) is gate
        events.append("copy")
        detached = replace(state, records=replace(state.records))
        copies.append(detached)
        return detached

    monkeypatch.setattr(pause, "_require_source", no_op)
    monkeypatch.setattr(pause, "require_cleanup_release_dispatch", no_op)
    monkeypatch.setattr(pause, "_lease_lifecycle_sources", lease)
    monkeypatch.setattr(pause, "_observe_pause_leased", witness)
    monkeypatch.setattr(capture, "_observe_pause_leased", witness)
    monkeypatch.setattr(capture, "lease_replay_capture", replay)
    monkeypatch.setattr(capture, "SourceReader", Reader)
    monkeypatch.setattr(capture, "_authority", lambda *args: ())
    monkeypatch.setattr(capture, "record_authority", lambda runtime: (record_pin,))
    monkeypatch.setattr(capture, "_metadata", lambda *args: (sum(charges), events.count("budget")))
    for name in (
        "_source",
        "_observation",
        "require_composite_bindings",
        "require_bounded_pending_payloads",
        "validate_managed_record_capture",
    ):
        monkeypatch.setattr(capture, name, no_op)

    inputs = dict(
        owner=owner,
        lifecycle=life,
        shared=shared,
        gate=gate,
        policy=SharingLimits(1, 3, 1),
        resource_available=no_op,
        limits=CompositeCaptureLimits(LifecycleCaptureLimits(4, 41), 16, 4, 8, 1),
        project_native=no_op,
        preflight=preflight,
        copy_state=copy_state,
        replay_inventory=object(),
    )
    return inputs, events, charges, copies, record_pin, other_pin


def test_single_charge_and_exact_final_records_before_release(interval):
    inputs, events, charges, copies, record_pin, other_pin = interval
    pair = capture.capture_paused_managed_composite(**inputs)
    assert charges == [8] and len(copies) == 2
    assert pair.composite.state is copies[1]
    assert pair.paused.records.metadata is copies[1].records
    assert copies[0].records.lifecycle == (8, 1)
    assert copies[1].records.lifecycle == (8, 2)
    assert pair.paused.sharing.admitted_updates == 2
    assert pair.paused.sharing.deferrals == (("paused", 7), ("work_quota", 1))
    assert pair.composite.authority == (other_pin, record_pin)
    assert len(pair.paused.records.authority) == 1
    assert pair.paused.records.authority[0] is record_pin
    assert events[:2] == ["begin", "pause"]
    assert events[-4:] == ["check", "pause", "release", "end"]
    assert events.count("preflight") == 5 and events.count("copy") == 2


def test_gate_and_distinct_reasons_exhaust_record_capacity(interval):
    inputs, events, charges, copies, *_ = interval
    inputs["limits"] = replace(inputs["limits"], records=LifecycleCaptureLimits(3, 41))
    with pytest.raises(ValueError, match="capacity"):
        capture.capture_paused_managed_composite(**inputs)
    assert events == ["begin", "pause", "end"] and not charges and not copies


def test_signed_counter_refusal_before_graph(interval):
    inputs, events, charges, copies, *_ = interval
    inputs["gate"]._deferrals["paused"] = 2**63
    with pytest.raises(ValueError, match="counters"):
        capture.capture_paused_managed_composite(**inputs)
    assert events == ["begin", "pause", "end"] and not charges and not copies


def test_retention_hold_cannot_supply_manual_pause(interval):
    inputs, events, charges, copies, *_ = interval
    inputs["gate"]._paused = False
    inputs["gate"]._retention_hold = object()
    with pytest.raises(PayloadOwnershipBusy, match="retention hold"):
        capture.capture_paused_managed_composite(**inputs)
    assert events == ["begin", "pause", "end"] and not charges and not copies


def test_paid_preflight_failure_releases_both_leases_and_keeps_charge(interval):
    inputs, events, charges, copies, *_ = interval

    def refuse(state, limits):
        if charges:
            raise ValueError("paid refusal")

    inputs["preflight"] = refuse
    with pytest.raises(ValueError, match="paid refusal"):
        capture.capture_paused_managed_composite(**inputs)
    assert charges == [8] and not copies and events[-2:] == ["release", "end"]


def test_late_gate_drift_rejects_the_pair_after_charge(interval):
    inputs, events, charges, copies, *_ = interval
    original = inputs["copy_state"]

    def drift(state, limits, memo):
        detached = original(state, limits, memo)
        if len(copies) == 2:
            inputs["gate"]._deferrals["paused"] += 1
        return detached

    inputs["copy_state"] = drift
    with pytest.raises(ValueError, match="sharing changed"):
        capture.capture_paused_managed_composite(**inputs)
    assert charges == [8] and events[-4:] == ["check", "pause", "release", "end"]
