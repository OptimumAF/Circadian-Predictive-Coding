"""Prepare an idle gate after worker loss under a surviving trusted coordinator.

The acknowledged generation, paused source, probe, policy and codec are independently
retained inputs. The result stays unpublished. No learner, runtime or publication
authority is reconstructed from component bytes.
"""

from collections.abc import Callable
from hashlib import sha256

from src.app.recovery_coordinator import RecoveryCoordinator
from src.app.resource_sharing import ServingPriorityGate, _UNPINNED_MUTEX
from src.core.checkpoint_codec import CheckpointCodec, CodecBinding, CodecLimits
from src.core.managed_lifecycle_validation import require_state_record
from src.core.recovery_authority import AuthorityRecord, validate_authority_record
from src.core.recovery_coordination import RecoveryCosts, RecoveryRegistration
from src.core.resource_sharing import SharingLimits, SharingSnapshot


# CPCGATE1: 8-byte tag, two 32-byte bindings and nine 8-byte counters.
_GATE_BYTES = 144


def prepare_paused_gate(
    coordinator: RecoveryCoordinator,
    *,
    acknowledged: AuthorityRecord,
    replacement: RecoveryRegistration,
    owner_id: str,
    gate: ServingPriorityGate,
    resource_available: Callable[[], bool],
    policy: SharingLimits,
    codec: CheckpointCodec[SharingSnapshot],
    expected_mutex: object = _UNPINNED_MUTEX,
) -> ServingPriorityGate:
    """Hand off the ended worker and stage a paid, manually paused gate once.

    The surviving supervisor must retain the original gate, policy, probe and
    acknowledged receipt outside worker storage. It must keep the source gate
    isolated through return and discard any unpublished result on later drift.
    Pass the independently retained original mutex to bind both paid leases.
    """
    # None is the legacy handoff default. This opt-in always requires a receipt.
    validate_authority_record(acknowledged)
    coordinator.handoff(replacement, owner_id, expected=acknowledged)

    def prepare() -> ServingPriorityGate:
        # Handoff and reservation use distinct exclusive lanes. Check the actual
        # registration and immediate successor again inside the paid lane.
        active = coordinator._current
        original, current = acknowledged.metadata, active.metadata
        if (
            coordinator._worker is not replacement
            or active.worker != replacement.identity
            or current.owner_id != owner_id
            or current.owner_epoch != original.owner_epoch + 1
            # Each paid change and its following host observation advance once.
            or current.sequence != original.sequence + 4
            or current.manifest != original.manifest
            or current.usage.checkpoint_attempts != original.usage.checkpoint_attempts + 2
            or current.usage.copied_bytes != original.usage.copied_bytes + 2 * _GATE_BYTES
            or current.usage.grants != original.usage.grants
            or current.usage.updates_admitted != original.usage.updates_admitted
            or current.usage.updates_completed != original.usage.updates_completed
        ):
            raise ValueError("paused preparation differs from the paid replacement generation")

        if (
            type(gate) is not ServingPriorityGate
            or not callable(resource_available)
            or gate._resource is not resource_available
        ):
            raise ValueError("paused replacement requires the retained gate and resource probe")
        require_state_record(policy, SharingLimits)
        SharingLimits.__post_init__(policy)
        observed = gate.observe_paused(expected_mutex=expected_mutex)
        if policy is gate._limits or observed.limits != policy:
            raise ValueError("paused gate differs from the independently retained sharing limits")

        manifest = original.manifest
        binding = CodecBinding(manifest.source_sha256, manifest.policy_sha256)
        limits = CodecLimits(_GATE_BYTES, 1, 1, 1)
        raw = codec.encode(observed, binding=binding, limits=limits)
        if (
            type(raw) is not bytes
            or len(raw) != _GATE_BYTES
            or sha256(raw).hexdigest() != manifest.sharing_sha256
        ):
            raise ValueError("paused gate differs from the acknowledged sharing digest")
        saved = codec.decode(
            raw, binding=binding, expected_sha256=manifest.sharing_sha256, limits=limits
        )
        if type(saved) is not SharingSnapshot or saved != observed:
            raise ValueError("decoded sharing history differs from the retained observation")
        # The codec runs outside the non-reentrant gate. Recheck the live
        # counters and resource identity together before creating a fresh lock.
        return gate._copy_paused_gate(observed, resource_available, expected_mutex=expected_mutex)

    # Handoff already spent one attempt. Reserve both logical record copies and
    # another attempt before observing the gate, including on late refusal.
    costs = RecoveryCosts(copy_bytes=2 * _GATE_BYTES, checkpoint_attempts=1)
    return coordinator.execute(costs, prepare)
