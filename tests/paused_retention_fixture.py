"""Invented paused records and independently pinned inputs for retention controls."""

from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from typing import Any, ParamSpec

from test_managed_paused_checkpoint_codec import AUTHORITY, BINDING, CAPTURE, LIMITS, invented

from src.adapters.managed_paused_checkpoint_codec import ManagedPausedCheckpointCodec
from src.adapters.sharing_checkpoint_codec import SharingCheckpointCodec
from src.core.consolidation_codec_policy import ConsolidationCodecPolicy
from src.core.data_lifecycle import DataConsent, DataProvenance, LifecycleDeclaration
from src.core.lifecycle_codec_policy import LifecycleCodecPolicy
from src.core.managed_lifecycle_state import LifecycleCaptureLimits
from src.core.managed_paused_capture import ManagedPausedCapture
from src.core.managed_record_codec_policy import ManagedRecordCodecPolicy
from src.core.recovery_admission import RecoveryManifest
from src.core.resource_sharing import SharingLimits

_P = ParamSpec("_P")


def assert_no_grant(check: Callable[_P, object], *args: _P.args, **kwargs: _P.kwargs) -> None:
    """Even a successful refusal check must never return a capability."""
    assert check(*args, **kwargs) is None


def literal(*, elapsed: bool = False) -> ManagedPausedCapture:
    """One replay declaration with an optional elapsed anchor and no auxiliary epoch."""
    original = invented()
    metadata = original.records.metadata
    life = metadata.lifecycle
    item = LifecycleDeclaration(
        ("episode", "sample"),
        DataProvenance("source", "subject", True, False),
        DataConsent(True, True),
        "replay",
    )
    owner = replace(
        life.owner,
        catalog=(item,),
        declaration_ticks=((item.key, 2),),
        declaration_seconds=((item.key, 2.0),) if elapsed else (),
    )
    accounting = life.lifecycle
    if elapsed:
        accounting = replace(
            accounting,
            policy=replace(accounting.policy, max_retention_seconds=5.0),
            last_seconds=4.0,
        )
    updated = replace(life, owner=owner, lifecycle=accounting)
    records = replace(original.records, metadata=replace(metadata, lifecycle=updated))
    return replace(original, records=records)


def options(original: ManagedPausedCapture) -> dict[str, Any]:
    """Pin the supplied original before a separate observation, even after withdrawal."""
    refs = {entry.path: entry.value for entry in original.records.authority}
    policy = refs["lifecycle._sharing_limits"]
    assert type(policy) is SharingLimits
    metadata = original.records.metadata
    life = metadata.lifecycle
    limits = LifecycleCaptureLimits(64, 128)
    record_policy = ManagedRecordCodecPolicy(
        LifecycleCodecPolicy(
            life.owner.limits,
            life.lifecycle.policy,
            None if life.driver is None else life.driver.limits,
            limits,
        ),
        ConsolidationCodecPolicy(metadata.owner.consolidation_limit, limits.max_identifier_bytes),
    )
    codec = ManagedPausedCheckpointCodec(
        policy, record_policy, original=original, capture_sha256=CAPTURE, authority_sha256=AUTHORITY
    )
    pair = codec.encode(original, binding=BINDING, limits=LIMITS)
    gate = SharingCheckpointCodec(policy).encode(original.sharing, binding=BINDING, limits=LIMITS)
    manifest = RecoveryManifest(
        source_sha256=BINDING.source_sha256,
        policy_sha256=BINDING.policy_sha256,
        payload_sha256=CAPTURE,
        native_sha256="5" * 64,
        inbox_sha256="6" * 64,
        consolidation_sha256="7" * 64,
        lifecycle_sha256=sha256(pair).hexdigest(),
        actor_sha256="8" * 64,
        sharing_sha256=sha256(gate).hexdigest(),
    )
    return {
        "owner": refs["root.owner"],
        "lifecycle": refs["root.lifecycle"],
        "shared": refs["lifecycle._shared"],
        "gate": refs["lifecycle._sharing"],
        "resource_available": refs["lifecycle._resource"],
        "policy": policy,
        "record_policy": record_policy,
        "original": original,
        "manifest": manifest,
        "authority_sha256": AUTHORITY,
        "limits": LIMITS,
        "tick": 4,
        "seconds": 4.0 if life.lifecycle.policy.max_retention_seconds is not None else None,
    }
