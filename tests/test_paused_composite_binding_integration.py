"""One idle TRAIN fixture through paid capture and in-memory manifest binding."""

from dataclasses import replace
from hashlib import sha256
from struct import Struct, pack

from src.adapters.coupled_composite_capture import (
    copy_coupled_composite,
    coupled_replay_inventory,
    preflight_coupled_composite,
    project_coupled_native,
)
from src.adapters.managed_record_checkpoint_codec import ManagedRecordCheckpointCodec
from src.adapters.paused_composite_manifest import bind_paused_manifest
from src.app.managed_composite_capture import capture_paused_managed_composite
from src.core.consolidation_codec_policy import ConsolidationCodecPolicy
from src.core.data_lifecycle import DataConsent, LifecycleLimits
from src.core.data_retention import DataRetentionPolicy
from src.core.lifecycle_codec_policy import LifecycleCodecPolicy
from src.core.managed_record_codec_policy import ManagedRecordCodecPolicy
from src.core.managed_record_state import RECORD_AUTHORITY_PATHS
from src.core.payload_bytes import PayloadCopyLimits
from src.core.payload_ownership import PayloadOwnershipLimits
from src.core.recovery_admission import RecoveryManifest
from src.core.resource_sharing import SharingLimits, SharingSnapshot
from test_coupled_composite_codec import BINDING, CAPTURE_LIMITS, LIMITS, independent_wire
from test_coupled_managed_composite_capture import (
    forbid_operations,
    graph_factory as graph_factory,
)


# Independent installation inputs for the literal PC fixture. No live authority
# is serialized or derived by hashing retained Python object identities.
SHARING = SharingLimits(2, 0, 1)
RECORDS = ManagedRecordCodecPolicy(
    LifecycleCodecPolicy(
        LifecycleLimits(8, 8),
        DataRetentionPolicy(
            4096,
            20,
            PayloadOwnershipLimits(8, 12),
            owned_payload_copies=PayloadCopyLimits(65536),
            max_retention_seconds=1000.0,
        ),
        None,
        CAPTURE_LIMITS.records,
    ),
    ConsolidationCodecPolicy(8, 128),
)
AUTHORITY = "c" * 64
ENVELOPE = Struct(">8s32sQQ32s32s")


def _expected_components(capture):
    # Idle manual pause uses one record and no deferral slots. Both encodings
    # must include the reduced record limit in their respective policy frames.
    reduced = replace(CAPTURE_LIMITS.records, max_records=63)
    graph = independent_wire(capture.composite.state, replace(CAPTURE_LIMITS, records=reduced))
    assert 0 < len(graph) < LIMITS.max_encoded_bytes
    sharing = pack(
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
    assert len(sharing) == 144

    # Build the expected frame without the binder or its envelope implementation.
    policy = replace(RECORDS, lifecycle=replace(RECORDS.lifecycle, capture_limits=reduced))
    records = capture.paused.records
    available = LIMITS.max_encoded_bytes - len(graph) - ENVELOPE.size - len(sharing)
    encoded = ManagedRecordCheckpointCodec(
        policy, original=records, authority_sha256=AUTHORITY
    ).encode(records, binding=BINDING, limits=replace(LIMITS, max_encoded_bytes=available))
    header = ENVELOPE.pack(
        b"CPCPAUS1",
        sha256(graph).digest(),
        len(sharing),
        len(encoded),
        sha256(sharing).digest(),
        sha256(encoded).digest(),
    )
    assert len(header) == 120
    envelope = header + sharing + encoded
    assert len(graph) + len(envelope) <= LIMITS.max_encoded_bytes
    return graph, envelope, sharing


def test_one_manual_pause_binds_final_charged_graph_records_and_gate(graph_factory, monkeypatch):
    source = graph_factory()
    forbid_operations(monkeypatch)
    life, shared = source["life"], source["shared"]
    gate = shared._sharing
    probe = gate._resource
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

    graph = capture.composite
    witness = capture.paused
    assert witness.sharing == SharingSnapshot(SHARING, 0, False, True, 0, ())
    assert witness.records.metadata is graph.state.records
    expected = tuple(ref for ref in graph.authority if ref.path in RECORD_AUTHORITY_PATHS)
    assert all(
        actual is original
        for actual, original in zip(witness.records.authority, expected, strict=True)
    )
    life_record = graph.state.records.lifecycle
    (declaration,) = life_record.owner.catalog
    assert declaration.consent == DataConsent(True, True) and declaration.retention == "replay"
    assert life_record.lifecycle.policy == RECORDS.lifecycle.lifecycle_policy
    assert graph.state.retained_payload_bytes == 24
    assert life_record.copy is not None and life_record.copy.charged_bytes == before + 24

    raw, envelope, sharing = _expected_components(capture)
    original = RecoveryManifest(*(char * 64 for char in "ab1234567"))
    result = bind_paused_manifest(
        capture,
        original=capture,
        gate=gate,
        resource_available=probe,
        binding=BINDING,
        original_manifest=original,
        policy=SHARING,
        record_policy=RECORDS,
        capture_limits=CAPTURE_LIMITS,
        limits=LIMITS,
        authority_sha256=AUTHORITY,
        capture_sha256=sha256(raw).hexdigest(),
    )
    assert result == replace(
        original,
        payload_sha256=sha256(raw).hexdigest(),
        lifecycle_sha256=sha256(envelope).hexdigest(),
        sharing_sha256=sha256(sharing).hexdigest(),
    )
    assert life._copy_budget._charged == before + 24
    assert gate.observe_paused() == witness.sharing
