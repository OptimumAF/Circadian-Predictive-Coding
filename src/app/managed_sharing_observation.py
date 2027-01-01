"""Observe the explicitly paused gate during one original managed source interval.

Inputs are independently retained installation references and collection limits.
The diagnostic calls return detached values. Only the opt-in capture keeps
the records' original references. No payload reads, port calls, copy
reservations, owner reconstruction or retained permissions.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from weakref import ReferenceType

from src.app.actor_shadow import _RuntimeLineage
from src.app.expiry_history_birth import require_expiry_birth_source
from src.app.expiry_release_proof import require_cleanup_release_dispatch
from src.app.managed_composite_bindings import _runtime as _require_runtime_bindings
from src.app.managed_composite_sources import SCHEMAS
from src.app.managed_data_lifecycle import ManagedDataLifecycle
from src.app.managed_experience import ManagedExperienceOwner
from src.app.managed_lifecycle_capture import _lease_lifecycle_sources
from src.app.managed_record_capture import _capture_managed_records_leased
from src.app.resource_sharing import ResourceSharedRuntime, ServingPriorityGate
from src.core.managed_lifecycle_state import LifecycleCaptureLimits, OwnershipEnrollment
from src.core.managed_lifecycle_validation import (
    require_lifecycle_capture_limits,
    require_state_record,
)
from src.core.managed_paused_capture import ManagedPausedCapture
from src.core.managed_record_state import ManagedRecordMetadata
from src.core.resource_sharing import SharingLimits, SharingSnapshot


_ORDINARY_SHARED_FIELDS = {
    "_runtime",
    "_sharing",
    "_action_envelope",
    "_action_pin",
    "_action_authority",
    "_action_limits",
    "_action_progress",
    "_action_gate",
}


def _require_source(
    owner: ManagedExperienceOwner,
    lifecycle: ManagedDataLifecycle,
    shared: ResourceSharedRuntime,
    gate: ServingPriorityGate,
    resource_available: Callable[[], bool],
) -> None:
    if (
        type(owner) is not ManagedExperienceOwner
        or type(lifecycle) is not ManagedDataLifecycle
        or type(shared) is not ResourceSharedRuntime
        or type(gate) is not ServingPriorityGate
        or vars(owner).get("_lifecycle") is not lifecycle
        or vars(lifecycle).get("_owner") is not owner
        or vars(owner).get("_shared") is not shared
        or vars(lifecycle).get("_shared") is not shared
        or vars(lifecycle).get("_sharing") is not gate
        or vars(lifecycle).get("_resource") is not resource_available
        or not callable(resource_available)
    ):
        raise ValueError("managed sharing observation requires the original owner, gate and probe")
    for value, fields in (
        (gate, SCHEMAS[ServingPriorityGate].keys() | {"_probing"}),
        (shared, _ORDINARY_SHARED_FIELDS),
    ):
        names = vars(value).keys()
        if len(names) != len(fields) or any(
            type(name) is not str or name not in fields for name in names
        ):
            raise ValueError("unsupported managed gate or shared wrapper schema")
    if shared._sharing is not gate or gate._resource is not resource_available:
        raise ValueError("managed sharing observation requires the original owner, gate and probe")
    # Check the installation record even when optional history is disabled.
    # Merely matching two current references would allow joint substitution.
    require_expiry_birth_source(lifecycle)


@contextmanager
def _lease_managed_pause_sources(
    owner: ManagedExperienceOwner,
    lifecycle: ManagedDataLifecycle,
    shared: ResourceSharedRuntime,
    gate: ServingPriorityGate,
    resource_available: Callable[[], bool],
    policy: SharingLimits,
    limits: LifecycleCaptureLimits,
) -> Iterator[
    tuple[SharingSnapshot, tuple[OwnershipEnrollment, ...], Callable[[int], None] | None]
]:
    """Hold the original leases through both internal projections and detachment."""
    require_lifecycle_capture_limits(limits)
    require_state_record(policy, SharingLimits)
    SharingLimits.__post_init__(policy)
    _require_source(owner, lifecycle, shared, gate, resource_available)
    # Before any holder can supply an exit callback, check the existing dispatch
    # pins. Bound that preflight by the caller as well as the registry policy.
    holders = lifecycle._registry._holders
    if type(holders) is not dict or len(holders) > limits.max_records:
        raise ValueError("managed sharing holder inventory exceeds capture bound")
    require_cleanup_release_dispatch(lifecycle)
    with _lease_lifecycle_sources(owner, limits=limits) as (life, retained, reserve):
        if life is not lifecycle:
            raise ValueError("managed sharing lifecycle changed during acquisition")
        view = _observe_pause_leased(owner, life, shared, gate, resource_available, policy)
        yield view, retained, reserve


def _observe_pause_leased(
    owner: ManagedExperienceOwner,
    life: ManagedDataLifecycle,
    shared: ResourceSharedRuntime,
    gate: ServingPriorityGate,
    resource_available: Callable[[], bool],
    policy: SharingLimits,
) -> SharingSnapshot:
    """Check installation and manual pause while holding the original gate lock."""
    _require_source(owner, life, shared, gate, resource_available)
    runtime = shared._runtime
    _require_runtime_bindings(owner, life, runtime)
    if (
        type(life._lineage) is not _RuntimeLineage
        or runtime._retired is not False
        or runtime._stopped is not False
        or runtime._inbox._stopped is not False
        or runtime._inbox._draining is not False
    ):
        raise ValueError("managed sharing requires the original live lineage")
    original = life._lineage._sharing
    if (
        type(original) is not tuple
        or len(original) != 2
        or any(type(pin) is not ReferenceType for pin in original)
    ):
        raise ValueError("unsupported sharing lineage pins")
    _RuntimeLineage.require_sharing(life._lineage, shared, gate)
    if life._failed is not False:
        raise ValueError("managed sharing observation requires healthy cleanup")
    ManagedDataLifecycle._require_retention_driver(life)
    if shared._action_envelope is not None or shared._action_pin is not None:
        raise ValueError("managed sharing observation cannot cover an adaptation envelope")
    authority = shared._action_authority
    if (
        type(authority) is not tuple
        or len(authority) != 3
        or authority[0] is not runtime
        or authority[1] is not gate
        or authority[2] is not life._budget
    ):
        raise ValueError("managed sharing runtime, gate or budget authority changed")
    # The lifecycle coordinator already holds the original non-reentrant lock.
    view = ServingPriorityGate._observe_paused_locked(gate)
    pinned = shared._action_limits
    if type(pinned) is not tuple or len(pinned) != 2:
        raise ValueError("missing original sharing wrapper policy")
    require_state_record(pinned[0], SharingLimits)
    SharingLimits.__post_init__(pinned[0])
    if (
        policy is gate._limits
        or policy is pinned[0]
        or view.limits != policy
        or view.limits != pinned[0]
    ):
        raise ValueError("managed sharing policy differs from the independent limits")
    return view


@contextmanager
def _lease_managed_pause(
    owner: ManagedExperienceOwner,
    lifecycle: ManagedDataLifecycle,
    shared: ResourceSharedRuntime,
    gate: ServingPriorityGate,
    resource_available: Callable[[], bool],
    policy: SharingLimits,
    limits: LifecycleCaptureLimits,
) -> Iterator[tuple[SharingSnapshot, tuple[OwnershipEnrollment, ...]]]:
    with _lease_managed_pause_sources(
        owner, lifecycle, shared, gate, resource_available, policy, limits
    ) as (view, retained, _):
        yield view, retained


def observe_managed_pause(
    owner: ManagedExperienceOwner,
    *,
    lifecycle: ManagedDataLifecycle,
    shared: ResourceSharedRuntime,
    gate: ServingPriorityGate,
    resource_available: Callable[[], bool],
    policy: SharingLimits,
    limits: LifecycleCaptureLimits,
) -> SharingSnapshot:
    """Check trusted installation inputs and detach one gate-local observation."""
    with _lease_managed_pause(
        owner, lifecycle, shared, gate, resource_available, policy, limits
    ) as (view, _):
        return view


@dataclass(frozen=True)
class ManagedPausedRecords:
    """Detached diagnostic values only. No authority, source handle or resume grant."""

    sharing: SharingSnapshot
    records: ManagedRecordMetadata


def observe_managed_paused_records(
    owner: ManagedExperienceOwner,
    *,
    lifecycle: ManagedDataLifecycle,
    shared: ResourceSharedRuntime,
    gate: ServingPriorityGate,
    resource_available: Callable[[], bool],
    policy: SharingLimits,
    limits: LifecycleCaptureLimits,
) -> ManagedPausedRecords:
    """Pair paid admissions and managed metadata at one explicitly paused instant."""
    captured = capture_managed_paused_records(
        owner,
        lifecycle=lifecycle,
        shared=shared,
        gate=gate,
        resource_available=resource_available,
        policy=policy,
        limits=limits,
    )
    return ManagedPausedRecords(captured.sharing, captured.records.metadata)


def capture_managed_paused_records(
    owner: ManagedExperienceOwner,
    *,
    lifecycle: ManagedDataLifecycle,
    shared: ResourceSharedRuntime,
    gate: ServingPriorityGate,
    resource_available: Callable[[], bool],
    policy: SharingLimits,
    limits: LifecycleCaptureLimits,
) -> ManagedPausedCapture:
    """Keep the paired records' original references for trusted local validation."""
    with _lease_managed_pause(
        owner, lifecycle, shared, gate, resource_available, policy, limits
    ) as (view, retained):
        bounded = _remaining_record_limits(view, limits)
        records = _capture_managed_records_leased(owner, lifecycle, retained, bounded)
        return ManagedPausedCapture(view, records)


def _remaining_record_limits(
    view: SharingSnapshot, limits: LifecycleCaptureLimits
) -> LifecycleCaptureLimits:
    # Charge the gate and each recorded deferral reason to the same history
    # cap before the cursor read or copy. The gate alone has a fixed reason set.
    counts = (
        view.limits.max_serving_requests,
        view.limits.max_admitted_updates,
        view.limits.max_updates_per_poll,
        view.admitted_updates,
        *(count for _, count in view.deferrals),
    )
    if any(count >= 2**63 for count in counts):
        raise ValueError("combined observation requires bounded sharing counters")
    remaining = limits.max_records - 1 - len(view.deferrals)
    if remaining < 1:
        raise ValueError("combined managed pause exceeds capture capacity")
    return LifecycleCaptureLimits(remaining, limits.max_identifier_bytes)
