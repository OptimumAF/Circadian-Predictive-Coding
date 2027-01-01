"""Refuse drift or expiry in a fresh paused observation. Never grant authority."""

from collections.abc import Callable
from hashlib import sha256

from src.adapters.managed_paused_checkpoint_codec import ManagedPausedCheckpointCodec
from src.adapters.sharing_checkpoint_codec import SharingCheckpointCodec
from src.app.managed_data_lifecycle import ManagedDataLifecycle
from src.app.managed_experience import ManagedExperienceOwner
from src.app.managed_sharing_observation import capture_managed_paused_records
from src.app.resource_sharing import ResourceSharedRuntime, ServingPriorityGate
from src.core.checkpoint_codec import CodecBinding, CodecLimits
from src.core.managed_lifecycle_validation import require_state_record
from src.core.managed_paused_capture import ManagedPausedCapture
from src.core.managed_record_codec_policy import ManagedRecordCodecPolicy
from src.core.paused_retention import require_paused_retention
from src.core.recovery_admission import RecoveryManifest
from src.core.resource_sharing import SharingLimits


def require_current_paused_retention(
    owner: ManagedExperienceOwner,
    *,
    lifecycle: ManagedDataLifecycle,
    shared: ResourceSharedRuntime,
    gate: ServingPriorityGate,
    resource_available: Callable[[], bool],
    policy: SharingLimits,
    record_policy: ManagedRecordCodecPolicy,
    original: ManagedPausedCapture,
    manifest: RecoveryManifest,
    authority_sha256: str,
    limits: CodecLimits,
    tick: int,
    seconds: float | None,
) -> None:
    """Check one observation against independent pins and caller-supplied trusted time.

    The source lease ends at capture. Success says nothing about subsequent
    changes, payload identity, eligibility or permission to resume.
    """
    require_state_record(manifest, RecoveryManifest)
    RecoveryManifest.__post_init__(manifest)
    require_state_record(limits, CodecLimits)
    CodecLimits.__post_init__(limits)
    binding = CodecBinding(manifest.source_sha256, manifest.policy_sha256)
    # Validate both policies, aggregate capacity and original before observation.
    codec = ManagedPausedCheckpointCodec(
        policy,
        record_policy,
        original=original,
        capture_sha256=manifest.payload_sha256,
        authority_sha256=authority_sha256,
    )
    current = capture_managed_paused_records(
        owner,
        lifecycle=lifecycle,
        shared=shared,
        gate=gate,
        resource_available=resource_available,
        policy=policy,
        limits=record_policy.lifecycle.capture_limits,
    )
    if current is original:
        raise ValueError("expected a fresh paused observation")

    # The pair binds the complete live references and paid history. The gate
    # also has an independent component pin in the original manifest.
    pair = codec.encode(current, binding=binding, limits=limits)
    if sha256(pair).hexdigest() != manifest.lifecycle_sha256:
        raise ValueError("paused pair differs from the lifecycle pin")
    sharing = SharingCheckpointCodec(policy).encode(current.sharing, binding=binding, limits=limits)
    if sha256(sharing).hexdigest() != manifest.sharing_sha256:
        raise ValueError("paused gate differs from the sharing pin")
    require_paused_retention(current.records.metadata, tick=tick, seconds=seconds)
