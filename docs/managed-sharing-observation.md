# Observe one paused managed gate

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
