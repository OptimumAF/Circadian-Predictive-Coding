"""Offline managed manifest binding for trusted, retained same-lease observations.

No installation, authority changes, live probes, publication or restore.
"""

from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from typing import cast

from src.adapters.coupled_composite_codec import CoupledCompositeCheckpointCodec
from src.adapters.managed_paused_checkpoint_codec import ManagedPausedCheckpointCodec
from src.adapters.sharing_checkpoint_codec import SharingCheckpointCodec
from src.app.managed_composite_capture import PausedCompositeCapture
from src.app.recovery_coordinator import RecoveryCoordinator
from src.app.resource_sharing import ServingPriorityGate
from src.core.checkpoint_codec import CodecBinding, CodecLimits, require_codec_digest
from src.core.managed_composite_state import (
    AuthorityPath,
    CompositeCaptureLimits,
    ManagedCompositeCapture,
    ManagedCompositeState,
    SourceRecord,
)
from src.core.managed_lifecycle_state import AuthorityReference
from src.core.managed_lifecycle_validation import require_state_record
from src.core.managed_paused_capture import ManagedPausedCapture
from src.core.managed_record_codec_policy import ManagedRecordCodecPolicy
from src.core.managed_record_state import RECORD_AUTHORITY_PATHS, ManagedRecordCapture
from src.core.recovery_admission import RecoveryManifest
from src.core.recovery_authority import AuthorityRecord, validate_authority_record
from src.core.resource_sharing import SharingLimits, SharingSnapshot


_GATE_BYTES = 144


def _require_projection(record: SourceRecord, sharing: SharingSnapshot) -> None:
    """The detached copy must describe the same idle gate as the paid witness."""
    require_state_record(record, SourceRecord)
    if (
        record.kind != "src.app.resource_sharing.ServingPriorityGate"
        or type(record.fields) is not tuple
        or len(record.fields) != 10
    ):
        raise ValueError("unsupported detached sharing record")
    fields = dict(record.fields)
    if (
        len(fields) != len(record.fields)
        or fields.get("_paused") is not True
        or fields.get("_training") is not False
        or fields.get("_checkpointing") is not False
        or type(fields.get("_serving")) is not int
        or fields["_serving"] != 0
        or type(fields.get("_admitted")) is not int
        or fields["_admitted"] != sharing.admitted_updates
    ):
        raise ValueError("detached gate differs from paused admissions")
    pinned = fields.get("_limits")
    require_state_record(pinned, SharingLimits)
    pinned = cast(SharingLimits, pinned)
    SharingLimits.__post_init__(pinned)
    counts = fields.get("_deferrals")
    if (
        pinned != sharing.limits
        or type(counts) is not dict
        or len(counts) != len(sharing.deferrals)
        or any(type(key) is not str or type(count) is not int for key, count in counts.items())
        or counts != dict(sharing.deferrals)
    ):
        raise ValueError("detached sharing policy or deferrals differ")
    for name in ("_resource", "_gate", "_retention_hold"):
        if name not in fields:
            raise ValueError("detached sharing port is missing")
        path = fields[name]
        require_state_record(path, AuthorityPath)
        path = cast(AuthorityPath, path)
        expected = "composite.sharing." + name
        if path.path != expected or path.present is not (name != "_retention_hold"):
            raise ValueError("detached sharing authority observations differ")


def _require_originals(capture, gate, resource_available, policy) -> None:
    composite, paused = capture.composite, capture.paused
    require_state_record(composite, ManagedCompositeCapture)
    require_state_record(composite.state, ManagedCompositeState)
    require_state_record(paused, ManagedPausedCapture)
    require_state_record(paused.records, ManagedRecordCapture)
    if (
        paused.records.metadata is not composite.state.records
        or type(composite.authority) is not tuple
        or type(paused.records.authority) is not tuple
        or len(paused.records.authority) != len(RECORD_AUTHORITY_PATHS)
    ):
        raise ValueError("expected one retained managed observation")
    refs: dict[str, object] = {}
    paired = []
    for item in composite.authority:
        require_state_record(item, AuthorityReference)
        if type(item.path) is not str or item.path in refs:
            raise ValueError("invalid original authority path")
        refs[item.path] = item.value
        if item.path in RECORD_AUTHORITY_PATHS:
            paired.append(item)
    if len(paired) != len(paused.records.authority) or any(
        original is not witness
        for original, witness in zip(paired, paused.records.authority, strict=True)
    ):
        raise ValueError("paired authority must retain original composite references")
    pinned = refs["lifecycle._sharing_limits"]
    require_state_record(pinned, SharingLimits)
    pinned = cast(SharingLimits, pinned)
    SharingLimits.__post_init__(pinned)
    if (
        type(gate) is not ServingPriorityGate
        or not callable(resource_available)
        or refs["lifecycle._sharing"] is not gate
        or refs.get("composite.sharing.original") is not gate
        or refs["lifecycle._resource"] is not resource_available
        or refs.get("composite.sharing._resource") is not resource_available
        or refs["sharing._gate"] is None
        or refs.get("composite.sharing._gate") is not refs["sharing._gate"]
        or refs["sharing._retention_hold"] is not None
        or refs.get("composite.sharing._retention_hold", False) is not None
        or pinned is policy
        or pinned != policy
    ):
        raise ValueError("original gate, probe, mutex or independent sharing policy differs")


def bind_paused_manifest(
    capture: PausedCompositeCapture,
    *,
    original: PausedCompositeCapture,
    gate: ServingPriorityGate,
    resource_available: Callable[[], bool],
    binding: CodecBinding,
    original_manifest: RecoveryManifest,
    policy: SharingLimits,
    record_policy: ManagedRecordCodecPolicy,
    capture_limits: CompositeCaptureLimits,
    limits: CodecLimits,
    authority_sha256: str,
    capture_sha256: str,
) -> RecoveryManifest:
    """Prepare only the three managed slots before creating any durable authority."""
    require_state_record(capture, PausedCompositeCapture)
    require_state_record(original_manifest, RecoveryManifest)
    RecoveryManifest.__post_init__(original_manifest)
    require_state_record(binding, CodecBinding)
    CodecBinding.__post_init__(binding)
    require_codec_digest(capture_sha256)
    require_codec_digest(authority_sha256)
    if (
        capture is not original
        or original_manifest.source_sha256 != binding.source_sha256
        or original_manifest.policy_sha256 != binding.policy_sha256
        or original_manifest.native_sha256 == capture_sha256
    ):
        raise ValueError("expected original managed capture and non-native binding")
    require_state_record(limits, CodecLimits)
    CodecLimits.__post_init__(limits)
    require_state_record(policy, SharingLimits)
    SharingLimits.__post_init__(policy)
    require_state_record(capture_limits, CompositeCaptureLimits)
    CompositeCaptureLimits.__post_init__(capture_limits)
    require_state_record(record_policy, ManagedRecordCodecPolicy)
    ManagedRecordCodecPolicy.__post_init__(record_policy)
    if record_policy.lifecycle.capture_limits != capture_limits.records:
        raise ValueError("managed capture and paused witness require one record allowance")
    _require_originals(capture, gate, resource_available, policy)
    paused = capture.paused
    gate_bytes = SharingCheckpointCodec(policy).encode(
        paused.sharing, binding=binding, limits=CodecLimits(_GATE_BYTES, 1, 1, 1)
    )
    if type(gate_bytes) is not bytes or len(gate_bytes) != _GATE_BYTES:
        raise ValueError("expected a complete canonical sharing component")
    _require_projection(capture.composite.state.sharing, paused.sharing)
    remaining = capture_limits.records.max_records - 1 - len(paused.sharing.deferrals)
    if remaining < 1:
        raise ValueError("paused composite exceeds original record allowance")
    reduced = replace(
        capture_limits, records=replace(capture_limits.records, max_records=remaining)
    )
    graph = CoupledCompositeCheckpointCodec(capture_limits=reduced).encode(
        capture.composite.state, binding=binding, limits=limits
    )
    if (
        type(graph) is not bytes
        or not 0 < len(graph) < limits.max_encoded_bytes
        or sha256(graph).hexdigest() != capture_sha256
    ):
        raise ValueError("composite differs from independent checkpoint digest or capacity")
    available = limits.max_encoded_bytes - len(graph)
    pair = ManagedPausedCheckpointCodec(
        policy,
        record_policy,
        original=original.paused,
        capture_sha256=capture_sha256,
        authority_sha256=authority_sha256,
    ).encode(paused, binding=binding, limits=replace(limits, max_encoded_bytes=available))
    if type(pair) is not bytes or not 0 < len(pair) <= available:
        raise ValueError("paired envelope exceeds combined byte allowance")
    return replace(
        original_manifest,
        payload_sha256=capture_sha256,
        lifecycle_sha256=sha256(pair).hexdigest(),
        sharing_sha256=sha256(gate_bytes).hexdigest(),
    )


def acknowledge_paused_manifest(
    coordinator: RecoveryCoordinator,
    *,
    initial: AuthorityRecord,
    manifest: RecoveryManifest,
    acknowledged: AuthorityRecord,
    limits: CodecLimits,
) -> AuthorityRecord:
    """Check the independently retained first receipt against the idle survivor."""
    validate_authority_record(initial)
    validate_authority_record(acknowledged)
    require_state_record(manifest, RecoveryManifest)
    RecoveryManifest.__post_init__(manifest)
    require_state_record(limits, CodecLimits)
    CodecLimits.__post_init__(limits)
    before, after = initial.metadata, acknowledged.metadata
    if (
        before.manifest != manifest
        or manifest.payload_sha256 == manifest.native_sha256
        or before.sequence != 0
        or before.owner_epoch != 0
        or before.stopped
        or before.uncertain_work
        or before.usage.checkpoint_attempts < 1
        or before.usage.copied_bytes < limits.max_encoded_bytes + _GATE_BYTES
    ):
        raise ValueError("expected the prepaid fresh managed generation")
    # Initialization changes only the report stamp and observed high water.
    expected = replace(
        before,
        sequence=1,
        observed_ns=after.observed_ns,
        usage=replace(before.usage, peak_rss_bytes=after.usage.peak_rss_bytes),
    )
    if (
        replace(initial, metadata=expected) != acknowledged
        or after.observed_ns < before.observed_ns
        or after.observed_ns - before.started_ns >= before.limits.max_elapsed_ns
        or after.usage.peak_rss_bytes < before.usage.peak_rss_bytes
    ):
        raise ValueError("acknowledgment differs from the first healthy report")
    if (
        type(coordinator) is not RecoveryCoordinator
        or coordinator._closed is not False
        or coordinator._failed is not False
        or coordinator._attempt is not None
        or coordinator._now != after.observed_ns
        or coordinator._peak != after.usage.peak_rss_bytes
    ):
        raise ValueError("expected the original ready coordinator at initialization")
    validate_authority_record(coordinator._current)
    if coordinator._current != acknowledged:
        raise ValueError("coordinator high water differs from independent acknowledgment")
    return acknowledged
