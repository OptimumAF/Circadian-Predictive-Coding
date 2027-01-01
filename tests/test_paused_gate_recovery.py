"""Only invented registrations, counters and observations. No publication or live worker."""

from dataclasses import dataclass, replace
from hashlib import sha256
from typing import NoReturn

import pytest

from src.adapters.sharing_checkpoint_codec import SharingCheckpointCodec
from src.app.paused_gate_recovery import prepare_paused_gate
from src.app.recovery_coordinator import RecoveryCoordinator
from src.app.resource_sharing import ServingPriorityGate
from src.core.checkpoint_codec import CodecBinding, CodecLimits
from src.core.recovery_admission import (
    RecoveryLimits,
    RecoveryManifest,
    RecoveryMetadata,
    RecoveryUsage,
)
from src.core.recovery_authority import AuthorityRecord, validate_authority_change
from src.core.recovery_observation import (
    RecoveryHostObservation,
    RecoveryProcessIdentity,
    anchored_clock_epoch,
)
from src.core.recovery_reporting import validate_authority_report
from src.core.resource_sharing import SharingLimits, SharingSnapshot


def forbidden_probe() -> bool:
    raise AssertionError("preparation called a resource probe")


@dataclass
class Registration:
    identity: RecoveryProcessIdentity
    ended: bool | None = False
    closed: bool = False

    def is_ended(self):
        assert not self.closed
        return self.ended

    def close(self):
        self.closed = True


class Host:
    def __init__(self, anchor):
        self.anchor = anchor
        self.epoch = anchored_clock_epoch(anchor)
        self.now = 600
        self.peak = 640
        self.samples = 0
        self.dispute_exit = False

    def observe(self, previous_owner=None):
        self.samples += 1
        assert self.samples <= 16
        assert previous_owner is not None
        return RecoveryHostObservation(
            self.epoch,
            self.now,
            512,
            self.peak,
            self.anchor,
            previous_owner.identity,
            False if self.dispute_exit else previous_owner.is_ended(),
        )


class Journal:
    def __init__(self, original):
        self.record = original
        self.debits: list[AuthorityRecord] = []

    def read(self):
        return self.record

    def advance(self, change):
        validate_authority_change(change)
        if change.expected != self.record:
            return False
        self.record = change.proposed
        self.debits.append(self.record)
        return True

    def report(self, report):
        validate_authority_report(report)
        if report.expected != self.record:
            return False
        self.record = report.proposed
        return True

    def publication_lease(self, expected) -> NoReturn:
        raise AssertionError("paused preparation requested publication authority")


class ObservedCodec:
    """Each callback sees the second committed debit, including on failure."""

    def __init__(self, lane):
        self.lane = lane
        self.calls: list[str] = []
        self.fault = ""

    def check(self, stage, binding, limits):
        self.lane.assert_paid()
        assert self.lane.old.closed
        assert self.lane.journal.record.metadata.stopped is False
        assert binding == self.lane.binding
        assert limits == CodecLimits(144, 1, 1, 1)
        self.calls.append(stage)
        if self.fault == stage:
            raise ValueError(f"fixture refused {stage}")

    def encode(self, state, *, binding, limits):
        self.check("encode", binding, limits)
        return self.lane.adapter.encode(state, binding=binding, limits=limits)

    def decode(self, raw, *, binding, expected_sha256, limits):
        self.check("decode", binding, limits)
        assert expected_sha256 == self.lane.receipt.metadata.manifest.sharing_sha256
        saved = self.lane.adapter.decode(
            raw, binding=binding, expected_sha256=expected_sha256, limits=limits
        )
        if self.fault == "changed":
            return replace(saved, admitted_updates=1)
        if self.fault == "drift":
            self.lane.gate._deferrals["paused"] = 4
        if self.fault == "late":
            self.lane.host.now = 1100
        return saved


class Lane:
    def __init__(self, *, copies=328, attempts=4, updates=3, quota=2):
        self.policy = SharingLimits(1, quota, 1)
        self.gate = ServingPriorityGate(self.policy, resource_available=forbidden_probe)
        self.gate.pause()
        # Literal prior paid work, without invoking an admission or serving request.
        self.gate._admitted = 2
        self.gate._deferrals = {"paused": 3, "serving_active": 1}
        self.saved = SharingSnapshot(
            self.policy, 0, False, True, 2, (("paused", 3), ("serving_active", 1))
        )
        self.binding = CodecBinding("1" * 64, "2" * 64)
        self.adapter = SharingCheckpointCodec(self.policy)
        wire = self.adapter.encode(
            self.saved, binding=self.binding, limits=CodecLimits(144, 1, 1, 1)
        )
        assert len(wire) == 144
        manifest = RecoveryManifest(
            self.binding.source_sha256,
            self.binding.policy_sha256,
            "3" * 64,
            "4" * 64,
            "5" * 64,
            "6" * 64,
            "7" * 64,
            "8" * 64,
            sha256(wire).hexdigest(),
        )
        self.anchor = Registration(RecoveryProcessIdentity(10, 100))
        self.old = Registration(RecoveryProcessIdentity(20, 200))
        self.new = Registration(RecoveryProcessIdentity(30, 300))
        self.host = Host(self.anchor.identity)
        initial = RecoveryMetadata(
            1,
            "session",
            self.host.epoch,
            "first",
            7,
            4,
            100,
            400,
            12,
            manifest,
            RecoveryLimits(updates, 1000, copies, 3, attempts, 1024),
            RecoveryUsage(3, 3, 40, 3, 2, 512),
            False,
            False,
        )
        self.before = AuthorityRecord(initial, self.anchor.identity, self.old.identity)
        self.journal = Journal(self.before)
        self.coordinator = RecoveryCoordinator(
            self.before, self.journal, self.host, self.anchor, self.old
        )
        # Init records a fresh observation. Keep its acknowledged value independently.
        self.receipt = replace(
            self.before,
            metadata=replace(
                initial,
                sequence=8,
                observed_ns=600,
                usage=replace(initial.usage, peak_rss_bytes=640),
            ),
        )
        assert self.journal.read() == self.receipt
        self.old.ended = True
        self.codec = ObservedCodec(self)

    def prepare(self, *, available=forbidden_probe):
        return prepare_paused_gate(
            self.coordinator,
            acknowledged=self.receipt,
            replacement=self.new,
            owner_id="next",
            gate=self.gate,
            resource_available=available,
            policy=self.policy,
            codec=self.codec,
        )

    def assert_handoff(self):
        change = self.journal.debits[0]
        assert change.worker == self.new.identity
        assert change.metadata.owner_id == "next"
        assert change.metadata.owner_epoch == 5
        assert change.metadata.usage == RecoveryUsage(3, 3, 40, 3, 3, 640)

    def assert_paid(self):
        self.assert_handoff()
        assert len(self.journal.debits) == 2
        assert self.journal.debits[1].metadata.usage == RecoveryUsage(3, 3, 328, 3, 4, 640)
        assert self.journal.record.metadata.usage == self.journal.debits[1].metadata.usage


@pytest.mark.parametrize("updates,quota", [(3, 5), (7, 2)])
def test_separate_paid_counts_survive_on_a_distinct_paused_gate(updates, quota):
    lane = Lane(updates=updates, quota=quota)
    prepared = lane.prepare()
    lane.assert_paid()
    assert lane.codec.calls == ["encode", "decode"]
    assert lane.old.closed and not lane.new.closed
    final = lane.journal.read().metadata
    assert not final.stopped and not final.uncertain_work
    assert final.manifest == lane.receipt.metadata.manifest
    assert final.limits == lane.receipt.metadata.limits
    assert final.started_ns == 100 and final.event_tick == 12
    assert prepared is not lane.gate and prepared._gate is not lane.gate._gate
    assert prepared._resource is forbidden_probe
    assert prepared.observe_paused() == lane.gate.observe_paused() == lane.saved
    assert prepared._deferrals is not lane.gate._deferrals


@pytest.mark.parametrize(
    "fault",
    [
        "still_live",
        "disputed",
        "ended_anchor",
        "ended_replacement",
        "unknown_replacement",
        "same_anchor",
        "same_worker",
        "clock_epoch",
        "backwards",
        "deadline",
        "rss",
        "stale",
        "absent",
        "forged_manifest",
        "journal",
    ],
)
def test_original_observation_and_independent_witness_must_agree_before_charging(fault):
    lane = Lane()
    if fault == "still_live":
        lane.old.ended = False
    elif fault == "disputed":
        lane.host.dispute_exit = True
    elif fault == "ended_anchor":
        lane.anchor.ended = True
    elif fault == "ended_replacement":
        lane.new.ended = True
    elif fault == "unknown_replacement":
        lane.new.ended = None
    elif fault == "same_anchor":
        lane.new.identity = lane.anchor.identity
    elif fault == "same_worker":
        lane.new.identity = lane.old.identity
    elif fault == "clock_epoch":
        lane.host.epoch = "another-clock"
    elif fault == "backwards":
        lane.host.now = 599
    elif fault == "deadline":
        lane.host.now = 1100
    elif fault == "rss":
        lane.host.peak = 1025
    elif fault == "stale":
        lane.receipt = lane.before
    elif fault == "absent":
        # Deliberately violate the typed contract to exercise runtime refusal.
        lane.receipt = None  # type: ignore[assignment]
    elif fault == "forged_manifest":
        original = lane.receipt.metadata
        other = replace(original.manifest, sharing_sha256="f" * 64)
        lane.receipt = replace(lane.receipt, metadata=replace(original, manifest=other))
    elif fault == "journal":
        lane.journal.record = lane.before
    with pytest.raises(ValueError):
        lane.prepare()
    assert not lane.journal.debits and not lane.codec.calls
    assert lane.journal.read().worker == lane.old.identity
    assert lane.gate.observe_paused() == lane.saved


@pytest.mark.parametrize("copies,attempts,paid", [(327, 4, 1), (328, 3, 1), (328, 2, 0)])
def test_copy_and_attempt_caps_refuse_before_preparation(copies, attempts, paid):
    lane = Lane(copies=copies, attempts=attempts)
    with pytest.raises(ValueError):
        lane.prepare()
    assert len(lane.journal.debits) == paid
    if paid:
        lane.assert_handoff()
    assert lane.journal.read().metadata.usage == RecoveryUsage(3, 3, 40, 3, 2 + paid, 640)
    assert lane.journal.read().metadata.stopped
    assert not lane.codec.calls


@pytest.mark.parametrize(
    "fault", ["counter", "history", "policy", "aliased", "probe", "active", "unpaused"]
)
def test_refuse_unbound_or_busy_gate_after_reservation(fault):
    lane = Lane()

    def substitute() -> bool:
        raise AssertionError("called substituted resource probe")

    if fault == "counter":
        lane.gate._admitted = 1
    elif fault == "history":
        lane.gate._deferrals["paused"] = 2
    elif fault == "policy":
        lane.policy = SharingLimits(1, 3, 1)
    elif fault == "aliased":
        lane.policy = lane.gate._limits
    elif fault == "active":
        lane.gate._serving = 1
    elif fault == "unpaused":
        lane.gate._paused = False
    before = lane.gate.snapshot()
    with pytest.raises(ValueError):
        lane.prepare(available=substitute if fault == "probe" else forbidden_probe)
    lane.assert_paid()
    assert lane.journal.read().metadata.stopped
    assert lane.gate.snapshot() == before


@pytest.mark.parametrize("fault", ["encode", "decode", "changed", "late", "drift"])
def test_failed_preparation_and_final_clock_refusal_retain_both_charges(fault):
    lane = Lane()
    lane.codec.fault = fault
    with pytest.raises(ValueError):
        lane.prepare()
    lane.assert_paid()
    assert lane.codec.calls == (["encode"] if fault == "encode" else ["encode", "decode"])
    assert lane.coordinator.terminal_confirmed and lane.journal.read().metadata.stopped
    before = lane.journal.read()
    with pytest.raises(ValueError, match="previously failed"):
        lane.prepare()
    assert lane.journal.read() == before
    # An intervening denial must survive rejection of that now-stale observation.
    expected = lane.saved
    if fault == "drift":
        expected = replace(expected, deferrals=(("paused", 4), ("serving_active", 1)))
    assert lane.gate.observe_paused() == expected
