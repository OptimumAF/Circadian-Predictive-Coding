"""One retained handoff over invented registrations. No worker, publication or training."""

from dataclasses import replace
from hashlib import sha256
from importlib import import_module
from threading import Lock
from unittest.mock import Mock

import pytest

from src.adapters.sharing_checkpoint_codec import SharingCheckpointCodec
from src.app.recovery_coordinator import RecoveryCoordinator
from src.app.resource_sharing import ServingPriorityGate
from src.core.checkpoint_codec import CodecBinding, CodecLimits
from src.core.managed_composite_state import CompositeCaptureLimits
from src.core.managed_record_state import RECORD_AUTHORITY_PATHS
from src.core.recovery_admission import RecoveryLimits, RecoveryMetadata, RecoveryUsage
from src.core.recovery_authority import AuthorityRecord
from src.core.recovery_observation import RecoveryProcessIdentity
from src.core.resource_sharing import SharingLimits
from test_paused_composite_manifest import (
    GRAPH,
    bound,
    capture,
    digest,
    original,
    records,
    resource,
)
from test_paused_gate_recovery import Host, Journal, Registration, forbidden_probe

retained = import_module("src.adapters.retained_paused_gate")


def inputs(*, wrong_capture=False):
    policy = SharingLimits(1, 2, 1)
    gate = ServingPriorityGate(policy, resource_available=resource)
    gate.pause()
    gate._admitted = 1
    gate._deferrals = {"paused": 2}
    record_policy, metadata = records()
    pair = capture("healthy", gate, policy, metadata)
    # Both projections agree even in the substituted-capture control.
    pin = object() if wrong_capture else gate._gate
    refs = tuple(
        replace(ref, value=pin) if ref.path in ("sharing._gate", "composite.sharing._gate") else ref
        for ref in pair.composite.authority
    )
    subset = tuple(ref for ref in refs if ref.path in RECORD_AUTHORITY_PATHS)
    pair = replace(
        pair,
        composite=replace(pair.composite, authority=refs),
        paused=replace(pair.paused, records=replace(pair.paused.records, authority=subset)),
    )
    return pair, dict(
        original=pair,
        gate=gate,
        resource_available=resource,
        policy=policy,
        binding=CodecBinding("1" * 64, "2" * 64),
        original_manifest=original(),
        record_policy=record_policy,
        capture_limits=CompositeCaptureLimits(
            record_policy.lifecycle.capture_limits, 128, 12, 64, 4
        ),
        limits=CodecLimits(512, 64, 2, 4),
        authority_sha256="a" * 64,
        capture_sha256=digest(GRAPH),
    )


class Lane:
    def __init__(self, monkeypatch, fault=""):
        self.anchor = Registration(RecoveryProcessIdentity(10, 100))
        self.worker = Registration(RecoveryProcessIdentity(20, 200))
        self.next = Registration(RecoveryProcessIdentity(30, 300))
        pair, options = inputs()
        self.gate = options["gate"]
        self.saved = pair.paused.sharing
        # Only the original offline binder is substituted. Stage the real canonical gate.
        wire = SharingCheckpointCodec(options["policy"]).encode(
            self.saved, binding=options["binding"], limits=CodecLimits(144, 1, 1, 1)
        )
        self.manifest = replace(bound(), sharing_sha256=sha256(wire).hexdigest())
        self.bind = Mock(return_value=self.manifest)
        monkeypatch.setattr(retained, "bind_paused_manifest", self.bind)
        self.witness = retained.RetainedPausedGate(
            pair, anchor=self.anchor, worker=self.worker, expected_mutex=self.gate._gate, **options
        )
        self.bind.assert_called_once_with(pair, **options)
        assert self.witness.manifest == self.manifest

        # Even an internally consistent first report must use the original registrations.
        if fault == "anchor value":
            self.anchor.identity = RecoveryProcessIdentity(11, 101)
        if fault == "worker value":
            self.worker.identity = RecoveryProcessIdentity(21, 201)
        anchor = replace(self.anchor) if fault == "anchor handle" else self.anchor
        worker = replace(self.worker) if fault == "worker handle" else self.worker
        self.host = Host(anchor.identity)
        manifest = self.manifest
        if fault == "manifest":
            manifest = replace(manifest, lifecycle_sha256="f" * 64)
        # 512 bytes of original allowance and a 144-byte gate. Two more copies cost 288.
        usage = RecoveryUsage(3, 3, 655 if fault == "underpaid" else 656, 3, 1, 512)
        limits = RecoveryLimits(3, 1000, 943 if fault == "short" else 944, 3, 3, 1024)
        metadata = RecoveryMetadata(
            1,
            "session",
            self.host.epoch,
            "first",
            0,
            0,
            100,
            400,
            12,
            manifest,
            limits,
            usage,
            False,
            False,
        )
        self.initial = AuthorityRecord(metadata, anchor.identity, worker.identity)
        self.journal = Journal(self.initial)
        self.coordinator = RecoveryCoordinator(
            self.initial, self.journal, self.host, anchor, worker
        )
        # Handwrite the first report independently of the journal and the coordinator.
        self.receipt = replace(
            self.initial,
            metadata=replace(
                metadata, sequence=1, observed_ns=600, usage=replace(usage, peak_rss_bytes=640)
            ),
        )
        assert self.receipt == self.journal.read() and self.receipt is not self.journal.read()
        self.worker.ended = worker.ended = True

    def prepare(self):
        return self.witness.prepare(
            self.coordinator,
            initial=self.initial,
            acknowledged=self.receipt,
            replacement=self.next,
            owner_id="next",
        )

    def assert_consumed(self):
        previous = self.journal.read()
        samples = self.host.samples
        with pytest.raises(ValueError, match="consumed"):
            self.prepare()
        assert self.journal.read() == previous and self.host.samples == samples
        assert self.bind.call_count == 1

    def assert_paid(self):
        handoff, charged = self.journal.debits
        assert handoff.worker == charged.worker == self.next.identity
        assert handoff.metadata.usage == RecoveryUsage(3, 3, 656, 3, 2, 640)
        assert charged.metadata.usage == RecoveryUsage(3, 3, 944, 3, 3, 640)
        assert self.journal.read().metadata.usage == charged.metadata.usage
        assert self.worker.closed and not self.next.closed


def test_the_first_source_observation_is_paid_and_the_copy_stays_private(monkeypatch):
    lane = Lane(monkeypatch)
    observe = ServingPriorityGate.observe_paused
    seen = []

    def paid(gate, **kwargs):
        lane.assert_paid()
        assert gate is lane.gate
        seen.append(gate)
        return observe(gate, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ServingPriorityGate, "observe_paused", paid)
        fresh = lane.prepare()
    assert seen == [lane.gate]
    lane.assert_paid()
    final = lane.journal.read().metadata
    assert not final.stopped and not final.uncertain_work
    assert final.owner_epoch == 1 and final.owner_id == "next"
    assert final.manifest == lane.manifest and final.limits == lane.initial.metadata.limits
    assert fresh is not lane.gate and fresh._gate is not lane.gate._gate
    assert fresh._resource is resource and fresh._deferrals is not lane.gate._deferrals
    assert fresh.observe_paused() == lane.saved == lane.gate.observe_paused()
    lane.assert_consumed()


@pytest.mark.parametrize("fault", ["agreed substitute", "wrong pin"])
def test_even_matching_projections_must_identify_the_original_mutex(monkeypatch, fault):
    pair, options = inputs(wrong_capture=fault == "agreed substitute")
    monkeypatch.setattr(retained, "bind_paused_manifest", Mock(return_value=bound()))
    with pytest.raises(ValueError, match="mutex"):
        retained.RetainedPausedGate(
            pair,
            anchor=Registration(RecoveryProcessIdentity(10, 100)),
            worker=Registration(RecoveryProcessIdentity(20, 200)),
            expected_mutex=object() if fault == "wrong pin" else options["gate"]._gate,
            **options,
        )


@pytest.mark.parametrize(
    "fault", ["anchor handle", "worker handle", "anchor value", "worker value"]
)
def test_a_consistent_first_report_cannot_replace_the_retained_registration(monkeypatch, fault):
    lane = Lane(monkeypatch, fault)
    with pytest.raises(ValueError, match="registration"):
        lane.prepare()
    assert not lane.journal.debits and lane.journal.read() == lane.receipt
    lane.assert_consumed()


@pytest.mark.parametrize("fault", ["underpaid", "manifest", "advanced", "invented"])
def test_only_the_prepaid_first_independent_receipt_is_eligible(monkeypatch, fault):
    lane = Lane(monkeypatch, fault)
    if fault == "advanced":
        lane.receipt = replace(lane.receipt, metadata=replace(lane.receipt.metadata, sequence=2))
    if fault == "invented":
        lane.receipt = replace(
            lane.receipt, metadata=replace(lane.receipt.metadata, observed_ns=601)
        )
    with pytest.raises(ValueError):
        lane.prepare()
    assert not lane.journal.debits and lane.journal.read().worker == lane.worker.identity
    lane.assert_consumed()


@pytest.mark.parametrize("fault", ["mutex", "resource", "history"])
def test_live_drift_is_a_paid_terminal_refusal(monkeypatch, fault):
    lane = Lane(monkeypatch)
    if fault == "mutex":
        lane.gate._gate = Lock()
    elif fault == "resource":
        lane.gate._resource = forbidden_probe
    else:
        lane.gate._deferrals["paused"] = 3
    with pytest.raises(ValueError):
        lane.prepare()
    lane.assert_paid()
    assert lane.coordinator.terminal_confirmed and lane.journal.read().metadata.stopped
    lane.assert_consumed()


def test_one_byte_short_preserves_the_handoff_without_copy(monkeypatch):
    lane = Lane(monkeypatch, "short")
    with pytest.raises(ValueError):
        lane.prepare()
    assert len(lane.journal.debits) == 1
    assert lane.journal.read().metadata.usage == RecoveryUsage(3, 3, 656, 3, 2, 640)
    assert lane.coordinator.terminal_confirmed and lane.journal.read().metadata.stopped
    lane.assert_consumed()
