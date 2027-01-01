"""One inert TRAIN graph through canonical binding and an unpublished, paid handoff.

The host, process identities, journal and independent supervisor inputs are literal
software controls. No worker process, live permission, model operation or installation.
"""

from dataclasses import replace
from hashlib import sha256
from struct import pack

from src.adapters.coupled_composite_capture import (
    copy_coupled_composite,
    coupled_replay_inventory,
    preflight_coupled_composite,
    project_coupled_native,
)
from src.adapters.retained_paused_gate import RetainedPausedGate
from src.app.managed_composite_capture import capture_paused_managed_composite
from src.app.recovery_coordinator import RecoveryCoordinator
from src.core.data_lifecycle import DataConsent
from src.core.recovery_admission import (
    RecoveryLimits,
    RecoveryManifest,
    RecoveryMetadata,
    RecoveryUsage,
)
from src.core.recovery_authority import AuthorityRecord
from src.core.recovery_observation import RecoveryProcessIdentity
from src.core.resource_sharing import SharingSnapshot
from test_coupled_composite_codec import BINDING, CAPTURE_LIMITS, LIMITS, independent_wire
from test_coupled_managed_composite_capture import (
    forbid_operations,
    graph_factory as graph_factory,
)
from test_paused_composite_binding_integration import AUTHORITY, RECORDS, SHARING
from test_paused_gate_recovery import Host, Journal, Registration


# Why this: the graph producer and the installed lifetime ledger are separate
# reservations. The binder's minimum alone cannot account for either one.
PRODUCER = 262_144
SOURCE = 65_536
BIND = 262_144 + 144
PREPAID = RecoveryUsage(0, 0, PRODUCER + SOURCE + BIND, 0, 1, 512)
CEILINGS = RecoveryLimits(0, 50_000_000_000, 590_256, 0, 3, 1000)
ORIGINAL = RecoveryManifest(*(char * 64 for char in "ab1234567"))
IDLE = SharingSnapshot(SHARING, 0, False, True, 0, ())


def _bind_installed_graph(source, anchor, worker):
    life, shared = source["life"], source["shared"]
    gate = shared._sharing
    mutex, probe = gate._gate, gate._resource
    before = life._copy_budget._charged
    capture = capture_paused_managed_composite(
        source["owner"],
        lifecycle=life,
        shared=shared,
        gate=gate,
        resource_available=probe,
        policy=SHARING,
        limits=CAPTURE_LIMITS,
        project_native=project_coupled_native,
        preflight=preflight_coupled_composite,
        copy_state=copy_coupled_composite,
        replay_inventory=coupled_replay_inventory,
    )
    state = capture.composite.state
    assert capture.paused.sharing == IDLE and capture.paused.records.metadata is state.records
    assert state.records.owner.budget_updates == state.records.owner.inbox_completed_updates == 0
    life_record = state.records.lifecycle
    (declaration,) = life_record.owner.catalog
    assert declaration.consent == DataConsent(True, True) and declaration.retention == "replay"
    assert life_record.lifecycle.policy == RECORDS.lifecycle.lifecycle_policy
    assert life_record.lifecycle.last_tick == 0 and life_record.lifecycle.last_seconds == 8.0
    assert not life_record.lifecycle.failed and not life_record.lifecycle.retention_fault
    assert state.retained_payload_bytes == 24
    assert life_record.copy is not None and life_record.copy.charged_bytes == before + 24 <= SOURCE

    # One independent producer frame, debiting one aggregate slot for the idle gate.
    reduced = replace(CAPTURE_LIMITS.records, max_records=63)
    graph = independent_wire(state, replace(CAPTURE_LIMITS, records=reduced))
    assert 0 < len(graph) <= PRODUCER
    digest = sha256(graph).hexdigest()
    retained = RetainedPausedGate(
        capture,
        original=capture,
        gate=gate,
        resource_available=probe,
        expected_mutex=mutex,
        anchor=anchor,
        worker=worker,
        binding=BINDING,
        original_manifest=ORIGINAL,
        policy=SHARING,
        record_policy=RECORDS,
        capture_limits=CAPTURE_LIMITS,
        limits=LIMITS,
        authority_sha256=AUTHORITY,
        capture_sha256=digest,
    )
    return retained, gate, mutex, probe, before + 24, digest


def _expected_manifest(digest, lifecycle_digest):
    gate = pack(
        ">8s32s32s9Q",
        b"CPCGATE1",
        bytes.fromhex(BINDING.source_sha256),
        bytes.fromhex(BINDING.policy_sha256),
        2,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    assert len(gate) == 144
    assert lifecycle_digest != ORIGINAL.lifecycle_sha256
    # Only the three managed slots change. Carry the production envelope pin
    # unchanged across every generation, without purchasing a second envelope.
    return replace(
        ORIGINAL,
        payload_sha256=digest,
        lifecycle_sha256=lifecycle_digest,
        sharing_sha256=sha256(gate).hexdigest(),
    )


def _fresh_authority(manifest, host, anchor, worker):
    initial = AuthorityRecord(
        RecoveryMetadata(
            1,
            "test-session",
            host.epoch,
            "first",
            0,
            0,
            100,
            400,
            0,
            manifest,
            CEILINGS,
            PREPAID,
            False,
            False,
        ),
        anchor.identity,
        worker.identity,
    )
    # The independent survivor expects a specific host report before initialization.
    receipt = replace(
        initial,
        metadata=replace(
            initial.metadata,
            sequence=1,
            observed_ns=600,
            usage=replace(PREPAID, peak_rss_bytes=640),
        ),
    )
    return initial, receipt


def _expected_handoff(receipt, replacement):
    handoff = replace(
        receipt,
        worker=replacement.identity,
        metadata=replace(
            receipt.metadata,
            owner_epoch=1,
            owner_id="next",
            sequence=2,
            usage=RecoveryUsage(0, 0, 589_968, 0, 2, 640),
        ),
    )
    paid = replace(
        handoff,
        metadata=replace(
            handoff.metadata, sequence=4, usage=RecoveryUsage(0, 0, 590_256, 0, 3, 640)
        ),
    )
    return handoff, paid


def test_installed_graph_manifest_reaches_only_an_unpublished_paused_successor(
    graph_factory, monkeypatch
):
    anchor = Registration(RecoveryProcessIdentity(10, 100))
    worker = Registration(RecoveryProcessIdentity(20, 200))
    replacement = Registration(RecoveryProcessIdentity(30, 300))
    host = Host(anchor.identity)
    assert PREPAID.copied_bytes == 589_968 and LIMITS.max_encoded_bytes + 144 == BIND

    source = graph_factory()
    forbid_operations(monkeypatch)
    bridge, gate, mutex, probe, charged, digest = _bind_installed_graph(source, anchor, worker)
    initial, receipt = _fresh_authority(bridge.manifest, host, anchor, worker)
    assert initial.metadata.manifest == _expected_manifest(digest, bridge.manifest.lifecycle_sha256)
    handoff, paid = _expected_handoff(receipt, replacement)
    journal = Journal(initial)

    with RecoveryCoordinator(initial, journal, host, anchor, worker) as coordinator:
        assert journal.read() == receipt and journal.read() is not receipt
        worker.ended = True  # Synthetic registration bit only. No process exits here.
        staged = bridge.prepare(
            coordinator,
            initial=initial,
            acknowledged=receipt,
            replacement=replacement,
            owner_id="next",
        )
        assert journal.debits == [handoff, paid]
        final = replace(paid, metadata=replace(paid.metadata, sequence=6))
        assert journal.read() == final
        assert worker.closed and not replacement.closed
        assert source["shared"]._sharing is gate and gate._gate is mutex
        assert staged is not gate and staged._gate is not mutex
        assert staged._resource is gate._resource is probe
        assert staged._deferrals is not gate._deferrals
        assert staged.observe_paused() == gate.observe_paused() == IDLE
        assert source["life"]._copy_budget._charged == charged

    assert journal.read() == replace(
        final, metadata=replace(final.metadata, sequence=7, stopped=True)
    )
    assert coordinator.terminal_confirmed and anchor.closed and replacement.closed
    assert host.samples == 6
