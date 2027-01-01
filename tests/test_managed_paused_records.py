"""One common gate/record interval with fake learners, zero updates and no sample rows."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields
from threading import Event

import pytest

from src.app import managed_record_capture as records
from src.app.managed_sharing_observation import (
    ManagedPausedRecords,
    observe_managed_pause,
    observe_managed_paused_records,
)
from src.app.payload_ownership import PayloadOwnershipBusy
from src.app.resource_sharing import ResourceSharedRuntime, ServingPriorityGate
from src.core.managed_lifecycle_state import LifecycleCaptureLimits
from src.core.managed_record_state import ManagedRecordMetadata
from src.core.resource_sharing import SharingLimits
from test_candidate_checkpoint import controller
from test_managed_experience import declaration
from test_managed_sharing_observation import fixture as paused_source


def test_paid_reservations_and_declared_withdrawal_stay_distinguishable():
    source = paused_source(lambda: True)
    owner, gate = source["owner"], source["gate"]
    owner.declare(declaration())
    first = observe_managed_paused_records(**source)
    assert type(first) is ManagedPausedRecords
    assert type(first.records) is ManagedRecordMetadata
    assert [field.name for field in fields(first)] == ["sharing", "records"]
    assert first.sharing == observe_managed_pause(**source)
    assert first.sharing.limits is not source["policy"]
    assert first.sharing.limits is not gate._limits
    assert first.records.lifecycle.owner.catalog[0] is not owner.declarations[0]
    assert (
        first.records.lifecycle.registry.limits is first.records.lifecycle.lifecycle.policy.holders
    )

    # A reservation spends sharing work even when no learner runs. Metadata
    # alone would miss it, and a gate read alone would miss the later opt-out.
    gate.resume()
    with gate.training(attempts=2) as admission:
        assert admission.allowed
    gate.pause()
    with gate.training() as refused:
        assert refused.reason == "paused"
    paid = observe_managed_paused_records(**source)
    assert paid.records == first.records
    assert first.sharing.admitted_updates == 0 and first.sharing.deferrals == ()
    assert paid.sharing.admitted_updates == 2 and paid.sharing.deferrals == (("paused", 1),)
    assert paid.records.owner.budget_updates == paid.records.owner.inbox_completed_updates == 0

    owner.opt_out("person")
    changed = observe_managed_paused_records(**source)
    assert changed.sharing == paid.sharing
    assert changed.records.lifecycle.owner.opted_out == ("person",)
    assert changed.records.lifecycle.owner.revoked_keys == (("e1", "s1"),)
    assert (
        not paid.records.lifecycle.owner.opted_out and not paid.records.lifecycle.owner.revoked_keys
    )
    assert (
        changed.records == records.capture_managed_records(owner, limits=source["limits"]).metadata
    )
    with pytest.raises(ValueError, match="opted out"):
        owner.declare(declaration("s2"))
    assert observe_managed_paused_records(**source) == changed


def test_read_validate_and_detach_keep_all_original_sources_pinned(monkeypatch):
    source = paused_source(optional=True)
    owner, life, gate = source["owner"], source["lifecycle"], source["gate"]
    actor = life._actor
    runtime = source["shared"]._runtime
    driver = life._retention_driver
    budget = life._copy_budget
    checkpoint = controller(source["shared"])
    locks = (
        driver._operation_gate,
        owner._gate,
        life._registry._gate,
        actor._read_gate,
        runtime._write_gate,
        checkpoint._gate,
        life._time_gate,
        budget._gate,
        gate._gate,
    )
    expected = observe_managed_paused_records(**source)
    assert expected.records.lifecycle.copy is not None
    assert expected.records.lifecycle.copy.charged_bytes == budget._charged == 0
    project = ServingPriorityGate._observe_paused_locked
    read = records.ActorShadowRuntime._read_consolidation_cursor
    detach = records.deepcopy
    validate = records.validate_managed_record_capture
    seen = []

    def inside(name):
        assert all(lock.locked() for lock in locks)
        with pytest.raises(PayloadOwnershipBusy):
            observe_managed_paused_records(**source)
        seen.append(name)

    def project_locked(value):
        inside("gate")
        return project(value)

    def read_locked(value):
        inside("cursor")
        return read(value)

    def copy_locked(value):
        assert type(value) is ManagedRecordMetadata
        inside("metadata copy")
        return detach(value)

    def validate_locked(value, limits):
        inside("validate")
        return validate(value, limits)

    with monkeypatch.context() as patch:
        patch.setattr(ServingPriorityGate, "_observe_paused_locked", project_locked)
        patch.setattr(records.ActorShadowRuntime, "_read_consolidation_cursor", read_locked)
        patch.setattr(records, "deepcopy", copy_locked)
        patch.setattr(records, "validate_managed_record_capture", validate_locked)
        assert observe_managed_paused_records(**source) == expected
    assert seen == ["gate", "cursor", "validate", "metadata copy", "validate"]
    assert budget._charged == 0 and all(not lock.locked() for lock in locks)

    for lock in locks:
        with lock, pytest.raises(PayloadOwnershipBusy):
            observe_managed_paused_records(**source)
        assert observe_managed_paused_records(**source) == expected
    with gate.serving(), pytest.raises(PayloadOwnershipBusy):
        observe_managed_paused_records(**source)
    assert observe_managed_paused_records(**source) == expected


def test_one_common_capacity_charges_the_gate_and_each_present_reason(monkeypatch):
    source = paused_source()
    gate = source["gate"]
    view = observe_managed_paused_records(**source)
    # This fresh installation has no catalog or consolidation history.
    count = 1 + len(view.records.lifecycle.registry.holders)
    exact = {**source, "limits": LifecycleCaptureLimits(count + 1, 128)}
    assert observe_managed_paused_records(**exact) == view
    with gate.training() as denied:
        assert denied.reason == "paused"
    with monkeypatch.context() as patch:
        patch.setattr(records, "deepcopy", lambda value: pytest.fail("copied oversized history"))
        with pytest.raises(ValueError, match="capacity"):
            observe_managed_paused_records(**exact)
        with pytest.raises(ValueError, match="identity"):
            observe_managed_paused_records(**{**source, "limits": LifecycleCaptureLimits(64, 1)})
    again = observe_managed_paused_records(
        **{**source, "limits": LifecycleCaptureLimits(count + 2, 128)}
    )
    assert again.records == view.records and again.sharing.deferrals == (("paused", 1),)
    assert observe_managed_pause(**exact) == again.sharing


def test_invalid_authority_pause_or_hold_never_reads_the_cursor(monkeypatch):
    source = paused_source()
    owner, life, wrapper, gate = (source[k] for k in ("owner", "lifecycle", "shared", "gate"))
    runtime = wrapper._runtime
    alias = ResourceSharedRuntime(runtime, gate)
    original = observe_managed_paused_records(**source)
    with monkeypatch.context() as patch:
        patch.setattr(
            records.ActorShadowRuntime,
            "_read_consolidation_cursor",
            lambda *_: pytest.fail("cursor read before source admission"),
        )
        with pytest.raises(ValueError, match="independent"):
            observe_managed_paused_records(**{**source, "policy": gate._limits})
        with pytest.raises(ValueError, match="independent"):
            observe_managed_paused_records(**{**source, "policy": SharingLimits(2, 3, 1)})
        with pytest.raises(ValueError, match="original owner"):
            observe_managed_paused_records(**{**source, "resource_available": lambda: True})
        with monkeypatch.context() as relabel:
            relabel.setattr(owner, "_shared", alias)
            relabel.setattr(life, "_shared", alias)
            with pytest.raises(ValueError):
                observe_managed_paused_records(**{**source, "shared": alias})
        with monkeypatch.context() as replace:
            replace.setattr(wrapper, "_action_authority", (runtime, gate, object()))
            with pytest.raises(ValueError, match="authority"):
                observe_managed_paused_records(**source)
        with monkeypatch.context() as replace:
            replace.setattr(runtime._inbox, "_unknown", True, raising=False)
            with pytest.raises(ValueError):
                observe_managed_paused_records(**source)
        with gate._checkpoint_lease(), pytest.raises(PayloadOwnershipBusy):
            observe_managed_paused_records(**source)
        token = object()
        gate._hold_retention(token)
        try:
            with pytest.raises(PayloadOwnershipBusy):
                observe_managed_paused_records(**source)
        finally:
            gate._release_retention(token)
        gate.resume()
        with pytest.raises(ValueError, match="manual pause"):
            observe_managed_paused_records(**source)
        gate.pause()
    assert observe_managed_paused_records(**source) == original


def test_pending_probe_keeps_both_views_unavailable_until_one_deferral(monkeypatch):
    entered, release = Event(), Event()

    def parked():
        entered.set()
        assert release.wait(4)
        return True

    source = paused_source(parked)
    gate = source["gate"]
    gate.resume()

    def reserve():
        with gate.training() as decision:
            return decision

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(reserve)
        try:
            assert entered.wait(2)
            gate.pause()
            with monkeypatch.context() as patch:
                patch.setattr(records, "deepcopy", lambda *_: pytest.fail("detached during probe"))
                with pytest.raises(PayloadOwnershipBusy, match="probe"):
                    observe_managed_paused_records(**source)
        finally:
            release.set()
        assert pending.result(timeout=2).reason == "paused"
    result = observe_managed_paused_records(**source)
    assert result.sharing.admitted_updates == 0 and result.sharing.deferrals == (("paused", 1),)
    assert result.records.owner.budget_updates == 0


def test_late_record_rejection_leaves_no_partial_pair_or_new_authority(monkeypatch):
    source = paused_source(optional=True)
    before = observe_managed_paused_records(**source)
    original = records.validate_managed_record_capture
    calls = 0

    def refuse_detached(capture, limits):
        nonlocal calls
        calls += 1
        original(capture, limits)
        if calls == 2:
            raise ValueError("detachment refused")

    with monkeypatch.context() as patch:
        patch.setattr(records, "validate_managed_record_capture", refuse_detached)
        with pytest.raises(ValueError, match="detachment refused"):
            observe_managed_paused_records(**source)
    assert calls == 2 and source["lifecycle"]._copy_budget._charged == 0
    assert observe_managed_paused_records(**source) == before
    with source["gate"].serving():
        pass


def test_pair_refuses_gate_counter_overflow_before_cursor_without_changing_gate_only_api(
    monkeypatch,
):
    source = paused_source()
    gate = source["gate"]
    with gate.training() as refusal:
        assert refusal.reason == "paused"
    with monkeypatch.context() as patch:
        patch.setitem(gate._deferrals, "paused", 2**63 - 1)
        assert observe_managed_paused_records(**source).sharing.deferrals == (
            ("paused", 2**63 - 1),
        )
        patch.setitem(gate._deferrals, "paused", 2**63)
        patch.setattr(
            records.ActorShadowRuntime,
            "_read_consolidation_cursor",
            lambda *_: pytest.fail("cursor"),
        )
        with pytest.raises(ValueError, match="bounded sharing counters"):
            observe_managed_paused_records(**source)
        assert observe_managed_pause(**source) == gate.snapshot()
    assert observe_managed_paused_records(**source).sharing.deferrals == (("paused", 1),)


def test_reject_malformed_record_after_valid_gate_without_copy_or_mutation(monkeypatch):
    source = paused_source()
    runtime = source["shared"]._runtime
    before = observe_managed_paused_records(**source)
    with monkeypatch.context() as patch:
        patch.setattr(runtime, "_attempted_ids", {"undeclared-1", "undeclared-2", "undeclared-3"})
        patch.setattr(records, "deepcopy", lambda *_: pytest.fail("unsafe copy"))
        with pytest.raises(ValueError, match="allowance"):
            observe_managed_paused_records(**source)
        assert observe_managed_pause(**source) == before.sharing
    assert observe_managed_paused_records(**source) == before
