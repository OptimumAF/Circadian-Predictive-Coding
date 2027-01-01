"""Paid paused-gate preparation must lease only the original mutex (#1013)."""

from contextlib import contextmanager
from threading import Lock

import pytest
from test_paused_gate_recovery import Lane, forbidden_probe

from src.app import resource_sharing as sharing
from src.app.paused_gate_recovery import prepare_paused_gate


@pytest.mark.parametrize(
    "stage,leases,reads,round_trip",
    [
        ("success", 2, 2, True),
        ("none", 0, 0, False),
        ("before", 0, 0, False),
        ("acquire-1", 1, 0, False),
        ("observed", 1, 1, False),
        ("decoded", 1, 1, True),
        ("acquire-2", 2, 1, True),
        ("construct", 2, 2, True),
    ],
)
def test_only_original_mutex_protects_paid_reads(monkeypatch, stage, leases, reads, round_trip):
    lane = Lane()
    gate = lane.gate
    pin = gate._gate
    substitute = Lock()
    lease = sharing.lease_payload_lock
    observe = sharing.ServingPriorityGate._observe_paused_locked
    decode = lane.codec.decode
    entered = 0
    observed = 0

    @contextmanager
    def inject_acquisition(lock, name):
        nonlocal entered
        lane.assert_paid()
        assert lock is pin
        with lease(lock, name):
            entered += 1
            if stage == f"acquire-{entered}":
                gate._gate = substitute
            yield

    def inject_read(owner):
        nonlocal observed
        assert owner is gate and pin.locked()
        observed += 1
        result = observe(owner)
        if stage == "observed":
            gate._gate = substitute
        return result

    def inject_decode(*args, **kwargs):
        assert not pin.locked()
        result = decode(*args, **kwargs)
        gate._gate = substitute
        return result

    def inject_construction():
        assert pin.locked()
        gate._gate = substitute
        return Lock()

    def prepare():
        return prepare_paused_gate(
            lane.coordinator,
            acknowledged=lane.receipt,
            replacement=lane.new,
            owner_id="next",
            gate=gate,
            resource_available=forbidden_probe,
            policy=lane.policy,
            codec=lane.codec,
            expected_mutex=None if stage == "none" else pin,
        )

    with monkeypatch.context() as patch:
        patch.setattr(sharing, "lease_payload_lock", inject_acquisition)
        patch.setattr(sharing.ServingPriorityGate, "_observe_paused_locked", inject_read)
        if stage == "before":
            gate._gate = substitute
        elif stage == "decoded":
            patch.setattr(lane.codec, "decode", inject_decode)
        elif stage == "construct":
            patch.setattr(sharing, "Lock", inject_construction)

        if stage == "success":
            prepared = prepare()
        else:
            with pytest.raises(ValueError, match="mutex"):
                prepare()

    lane.assert_paid()
    assert lane.old.closed
    assert (entered, observed) == (leases, reads)
    assert lane.codec.calls == (["encode", "decode"] if round_trip else [])
    assert not pin.locked() and not substitute.locked()
    assert gate._gate is (pin if stage in ("success", "none") else substitute)
    if stage == "success":
        assert not lane.journal.record.metadata.stopped
        assert prepared is not gate and prepared._gate is not pin
        assert prepared._resource is forbidden_probe
        assert prepared._deferrals is not gate._deferrals
        assert prepared.observe_paused() == lane.saved
    else:
        assert lane.coordinator.terminal_confirmed and lane.journal.record.metadata.stopped
