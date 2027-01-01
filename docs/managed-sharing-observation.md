# Observe paused sharing and managed records

Use `observe_managed_pause` when a caller needs the paid work and deferrals
of one ordinary managed TRAIN gate. Retain the installation inputs at composition
time. Supply the original callable itself, including the originally bound method
object if applicable. Supply the declared sharing policy independently of the
gate and wrapper copies. A new wrapper around the same gate has a separate
decision history, so the observation checks the original wrapper and lineage.

```python
from src.app.managed_sharing_observation import observe_managed_pause
from src.core.managed_lifecycle_state import LifecycleCaptureLimits

# The application already installed owner, lifecycle, shared and gate.
# probe and declared_limits are the original constructor inputs.
gate.pause()
view = observe_managed_pause(
    owner,
    lifecycle=lifecycle,
    shared=shared,
    gate=gate,
    resource_available=probe,
    policy=declared_limits,
    limits=LifecycleCaptureLimits(max_records=64, max_identifier_bytes=128),
)
```

The caller owns pause and resume. A failed observation leaves that choice with
the caller. The API makes a single nonblocking acquisition attempt at each
source in the [managed source interval](coupled-managed-capture.md), including
the enrolled actor, candidate and controllers, retention locks, optional copy
budget and sharing lock. It uses the [paused observation](resource-sharing.md)
inside that interval. Calling the public gate reader there would reacquire a
non-reentrant mutex.

An outstanding probe, active request, training reservation, checkpoint or
retention hold raises `PayloadOwnershipBusy`. A missing explicit pause, foreign
root or port, changed limits, cleanup fault, terminal driver or unsupported
schema raises `ValueError`. On refusal, let the current operation finish or
correct the source before making a separately bounded attempt. Original
in-process candidate handoffs can continue on the same lineage and paid quota.

The result is a detached `SharingSnapshot` at one instant. Operations may
resume as soon as the leases release. This call reads no experience payload,
spends no copy allowance and calls no resource or time port. Without a time
read it cannot authorize data access or certify retention freshness. Adaptation
ledgers, external provider state, sampler and replay ledgers lie outside the
observation. It grants no recovery, update or restore rights and constructs no
owner. An application requiring more state must validate all relevant sources
together inside the same interval.

## When admission costs and consent history must agree

Use `observe_managed_paused_records` for a point-in-time view of both paid
admissions and the [managed record fields](managed-record-checkpoints.md).
It takes the same inputs as the gate-only call. Select one call for the
question at hand. Between two public calls, a gate reservation can spend
attempts while the learner completes zero updates. A later opt-out can
change the revocation history while every admission counter stays fixed.

```python
from src.app.managed_sharing_observation import observe_managed_paused_records
from src.core.managed_lifecycle_state import LifecycleCaptureLimits

# Same installed sources and explicit caller-owned pause as above.
observation = observe_managed_paused_records(
    owner,
    lifecycle=lifecycle,
    shared=shared,
    gate=gate,
    resource_available=probe,
    policy=declared_limits,
    limits=LifecycleCaptureLimits(max_records=64, max_identifier_bytes=128),
)
admissions = observation.sharing.admitted_updates
completed = observation.records.owner.budget_updates
withdrawals = observation.records.lifecycle.owner.opted_out
```

Both projections use one nonblocking acquisition of the original source
leases. The paused gate stays locked through the consolidated history read,
validation, one detached metadata copy and validation of that copy. A
second public call under those locks would reacquire non-reentrant gates.
The gate projection builds fresh limits and immutable reason/count pairs.
The single record copy preserves internal metadata aliases. Original
authority references stay internal to this diagnostic call.
The frozen result exposes `sharing` and `records`. A rejected
read, copy or validation releases the leases without returning either field.

For the combined call, reserve one record slot for the gate and one for
each distinct recorded deferral reason. Apply the remainder of
`limits.max_records` to the usual joint runtime, consolidation and lifecycle
histories. For example, three holder enrollments and one paused reason with
empty histories need six slots (three holders, one owner observation, one
gate and one reason). More deferrals for the same reason increase its
counter in place. All sharing limits, admissions and recorded counts in the
combined view must fit a nonnegative signed 64-bit integer. The existing
gate-only policy and standalone record format keep their original bounds.

Treat the result as sensitive diagnostic metadata. It can include subject
identifiers, consent, provenance, revocations and logical time anchors. A
later opt-out leaves previously detached caller copies intact. Recheck
current consent and expiry through the original owner before any permitted
use. Equality of old observations cannot authenticate a later owner or
prove fresh access. No checkpoint installation, retention renewal, label
access or process restart follows from this operation.

The [paired controls](../tests/test_managed_paused_records.py) use inert
ports, metadata declarations without experience rows and paid reservations
without learner calls. They check the common lease interval, count and
identity bounds, a pending probe, retention and service conflicts, release
after a rejected projection and fresh reads after withdrawal. Durable
managed continuation still requires independent current consent, clock,
process and budget evidence.

## Keep the original record references for a local checkpoint

Use `capture_managed_paused_records` with the same arguments in place of the
combined diagnostic call when trusted local code needs the original
[managed record capture](../src/core/managed_record_state.py). The
[paired result](../src/core/managed_paused_capture.py) exposes the detached
gate in `pair.sharing`, detached history in `pair.records.metadata` and
the original reference tuple in `pair.records.authority`. Keep that tuple
private to the installation. It can retain live owners and their payloads.
Discard it when local validation ends. Use the diagnostic call for reporting.

Why this matters. Reading the gate and then capturing records separately
allows an intervening reservation or withdrawal. The opt-in call keeps the
validated record capture from the same paused interval. It applies the same
aggregate history and counter bounds. It releases the leases before returning,
so later changes can already have occurred. A frozen pair cannot authenticate
its own origin, establish current consent or grant a restart. Keep the
original source and policy bindings separately. Never serialize the live
references or pass the pair to a generic deep copy.

The [handoff controls](../tests/test_managed_paused_capture.py) use literal
values at both internal boundaries. They check the original reference handoff,
diagnostic projection, capacity charges and exit on refusal. Live concurrency
and durable recovery require separate evidence.
