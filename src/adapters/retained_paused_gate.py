"""Retain live supervisor pins from a managed pause through one offline staging attempt.

Inputs come from the trusted surviving owner, never proposed checkpoint bytes.
Outputs are a fresh-generation manifest and, after separately verified handoff,
an unpublished idle gate. No installation, observation adapter or restart.
"""

from _thread import LockType
from collections.abc import Callable
from dataclasses import replace
from threading import Lock

from src.adapters.paused_composite_manifest import (
    acknowledge_paused_manifest,
    bind_paused_manifest,
)
from src.adapters.sharing_checkpoint_codec import SharingCheckpointCodec
from src.app.managed_composite_capture import PausedCompositeCapture
from src.app.paused_gate_recovery import prepare_paused_gate
from src.app.resource_sharing import ServingPriorityGate
from src.app.recovery_coordinator import RecoveryCoordinator
from src.core.checkpoint_codec import CodecBinding, CodecLimits
from src.core.managed_composite_state import CompositeCaptureLimits
from src.core.managed_record_codec_policy import ManagedRecordCodecPolicy
from src.core.recovery_admission import RecoveryManifest
from src.core.recovery_authority import AuthorityRecord
from src.core.recovery_coordination import RecoveryRegistration
from src.core.recovery_observation import RecoveryProcessIdentity, validate_process_identity
from src.core.resource_sharing import SharingLimits


def _registration_identity(registration: RecoveryRegistration) -> RecoveryProcessIdentity:
    identity = registration.identity
    validate_process_identity(identity)
    # Remember the physical identity separately even if the port reuses one record.
    return replace(identity)


class RetainedPausedGate:
    """Supervisor-local, one-use bridge for the original manually paused source."""

    def __init__(
        self,
        capture: PausedCompositeCapture,
        *,
        original: PausedCompositeCapture,
        gate: ServingPriorityGate,
        resource_available: Callable[[], bool],
        expected_mutex: object,
        anchor: RecoveryRegistration,
        worker: RecoveryRegistration,
        binding: CodecBinding,
        original_manifest: RecoveryManifest,
        policy: SharingLimits,
        record_policy: ManagedRecordCodecPolicy,
        capture_limits: CompositeCaptureLimits,
        limits: CodecLimits,
        authority_sha256: str,
        capture_sha256: str,
    ) -> None:
        """Bind once with original installation pins and independently prepaid limits."""
        self._anchor_id = _registration_identity(anchor)
        self._worker_id = _registration_identity(worker)
        if anchor is worker or self._anchor_id == self._worker_id:
            raise ValueError("distinct original anchor and worker registrations required")
        if (
            type(gate) is not ServingPriorityGate
            or type(expected_mutex) is not LockType
            or getattr(gate, "_gate", None) is not expected_mutex
        ):
            raise ValueError("expected the original sharing gate mutex")
        manifest = bind_paused_manifest(
            capture,
            original=original,
            gate=gate,
            resource_available=resource_available,
            binding=binding,
            original_manifest=original_manifest,
            policy=policy,
            record_policy=record_policy,
            capture_limits=capture_limits,
            limits=limits,
            authority_sha256=authority_sha256,
            capture_sha256=capture_sha256,
        )
        # The binder checked that both records kept the same lock. The
        # independently retained installation must also identify that lock.
        if not any(
            ref.path == "sharing._gate" and ref.value is expected_mutex
            for ref in original.paused.records.authority
        ):
            raise ValueError("original sharing mutex differs from the retained capture")
        self._manifest = manifest
        self._gate, self._resource, self._mutex = gate, resource_available, expected_mutex
        self._policy, self._limits = replace(policy), replace(limits)
        self._anchor, self._worker = anchor, worker
        self._claim = Lock()

    @property
    def manifest(self) -> RecoveryManifest:
        """The supervisor supplies these pins when independently creating generation zero."""
        return replace(self._manifest)

    def prepare(
        self,
        coordinator: RecoveryCoordinator,
        *,
        initial: AuthorityRecord,
        acknowledged: AuthorityRecord,
        replacement: RecoveryRegistration,
        owner_id: str,
    ) -> ServingPriorityGate:
        """Consume this bridge even on refusal. Never resume or publish either gate."""
        # A shallow copy shares this permanent latch. Claim before asking any
        # port for its identity so even reentry during preflight cannot retry.
        if not self._claim.acquire(blocking=False):
            raise ValueError("retained paused gate already consumed")
        receipt = acknowledge_paused_manifest(
            coordinator,
            initial=initial,
            manifest=self._manifest,
            acknowledged=acknowledged,
            limits=self._limits,
        )
        if (
            coordinator._anchor is not self._anchor
            or coordinator._worker is not self._worker
            or initial.anchor != self._anchor_id
            or initial.worker != self._worker_id
            or _registration_identity(self._anchor) != self._anchor_id
            or _registration_identity(self._worker) != self._worker_id
        ):
            raise ValueError("original coordinator registration or process identity changed")
        return prepare_paused_gate(
            coordinator,
            acknowledged=receipt,
            replacement=replacement,
            owner_id=owner_id,
            gate=self._gate,
            resource_available=self._resource,
            policy=self._policy,
            codec=SharingCheckpointCodec(self._policy),
            expected_mutex=self._mutex,
        )
