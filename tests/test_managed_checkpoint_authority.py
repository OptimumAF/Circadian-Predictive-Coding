"""Same-gate wrapper substitution after an ordinary or managed in-process restore."""

import pytest

from src.app.managed_record_capture import capture_managed_records
from src.app.resource_sharing import ResourceSharedRuntime
from src.core.managed_lifecycle_state import LifecycleCaptureLimits
from test_actor_shadow import queue
from test_candidate_checkpoint import controller
from test_managed_data_lifecycle import setup as managed
from test_managed_experience import declaration, record
from test_resource_sharing import shared


def test_original_wrapper_keeps_outstanding_checkpoint_after_same_gate_alias_refusal():
    wrapper, old, clock, gate, _, budget = shared()
    queue(old)
    clock.advance_to(3)
    assert len(wrapper.train_ready().updates) == 1
    gate.pause()
    actor = wrapper.predict(["x"])
    control = controller(wrapper)
    current = control.restore(control.capture())
    assert old._retired and wrapper._runtime is current
    pending = control.capture()
    spent = gate.snapshot()
    alias = ResourceSharedRuntime(current, gate)

    with pytest.raises(ValueError, match="original sharing wrapper"):
        controller(alias).capture()

    assert alias.predict(["x"]) == actor and wrapper.predict(["x"]) == actor
    assert wrapper._runtime is current and not current._retired
    replacement = control.restore(pending)
    assert current._retired and wrapper._runtime is replacement
    assert replacement.actor is old.actor and replacement._budget is budget
    assert gate.snapshot() == spent and budget.updates_completed == 1
    gate.resume()
    assert wrapper.train_ready().updates == ()


def test_managed_restore_rejects_alias_enrollment_and_retains_live_record_authority():
    owner, cleanup, wrapper, old, clock, gate, _, budget = managed()
    owner.declare(declaration())
    record(owner)
    clock.advance_to(3)
    assert len(wrapper.train_ready().updates) == 1
    gate.pause()
    actor = wrapper.predict(["x"])
    control = controller(wrapper)
    limits = LifecycleCaptureLimits(64, 128)
    initial = capture_managed_records(owner, limits=limits)
    lineage = old._payload_lineage

    current = control.restore(control.capture())
    before = capture_managed_records(owner, limits=limits)
    alias = ResourceSharedRuntime(current, gate)
    paid = gate.snapshot()
    # Managed ownership refuses the controller itself, before any snapshot can copy state.
    with pytest.raises(ValueError, match="original sharing authority"):
        controller(alias)
    assert wrapper._runtime is current and not current._retired
    assert alias.predict(["x"]) == actor and wrapper.predict(["x"]) == actor

    replacement = control.restore(control.capture())
    after = capture_managed_records(owner, limits=limits)
    for capture, runtime in ((initial, old), (before, current), (after, replacement)):
        refs = {item.path: item.value for item in capture.authority}
        assert refs["runtime.root"] is refs["shared.runtime"] is runtime
        assert refs["runtime.lineage"] is refs["lifecycle._lineage"] is lineage
        assert refs["runtime.actor"] is old.actor
        assert refs["runtime.budget"] is budget and refs["inbox.clock"] is clock
        assert refs["owner._shared"] is wrapper and refs["lifecycle._sharing"] is gate
        assert capture.metadata.lifecycle.owner == initial.metadata.lifecycle.owner
        assert (
            capture.metadata.owner.budget_updates
            == capture.metadata.owner.inbox_completed_updates
            == 1
        )

    assert after.metadata.lifecycle.registry.total_enrollments == (
        before.metadata.lifecycle.registry.total_enrollments + 1
    )
    assert cleanup.admitted_payload_bytes == initial.metadata.lifecycle.lifecycle.admitted_bytes
    assert gate.snapshot() == paid and budget.updates_completed == 1
    assert current._retired and wrapper._runtime is replacement
    with pytest.raises(ValueError, match="retired"):
        old.train_ready()
    assert wrapper.predict(["x"]) == actor
    gate.resume()
    owner.declare(declaration("s2"))
    record(owner, "s2")
    (update,) = wrapper.train_ready().updates
    assert update.sample_id == "s2" and update.update_number == 2
    assert gate.snapshot().admitted_updates == budget.updates_completed == 2
