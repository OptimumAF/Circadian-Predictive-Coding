"""Refuse stale retention metadata without consulting clocks or granting authority."""

from math import isfinite
from sys import float_info

from src.core.managed_record_state import ManagedRecordMetadata


def _require_unexpired(start: float, limit: float, seconds: float) -> None:
    # Epoch and cap may both be native integers. Their sum can exceed the
    # finite clock range even though the codec admitted each operand.
    deadline = start + limit
    if not seconds < deadline <= float_info.max:
        raise ValueError("elapsed retention deadline expired or nonfinite")


def require_paused_retention(
    metadata: ManagedRecordMetadata, *, tick: int, seconds: float | None
) -> None:
    """Check already codec-validated records against trusted current clock samples.

    Matching historical records can still contain a withdrawal or an expired
    declaration. A successful check neither renews an anchor nor grants reuse.
    """
    if type(metadata) is not ManagedRecordMetadata:
        raise ValueError("expected validated paired retention metadata")
    runtime = metadata.owner
    snapshot = metadata.lifecycle
    owner, state = snapshot.owner, snapshot.lifecycle
    if runtime.stopped or runtime.retired or runtime.inbox_stopped or not runtime.payload_ready:
        raise ValueError("paused owner stopped, retired or unavailable")
    if snapshot.driver is not None:
        raise ValueError("paused retention does not support a driver")
    if state.failed or state.retention_fault:
        raise ValueError("paused lifecycle failed or reported a retention fault")
    if owner.opted_out or owner.revoked_keys:
        raise ValueError("paused retention includes an opt-out or revoked key")

    # Inbox and lifecycle may last have observed different logical ticks.
    if type(tick) is not int or not 0 <= tick < 2**63:
        raise ValueError("expected an exact nonnegative bounded retention tick")
    if tick < state.last_tick or tick < runtime.inbox_last_tick:
        raise ValueError("retention tick moved backwards")
    for _, declared in owner.declaration_ticks:
        if tick >= declared + state.policy.max_retention_ticks:
            raise ValueError("declaration tick retention expired")

    limit = state.policy.max_retention_seconds
    if limit is None:
        if seconds is not None:
            raise ValueError("unexpected elapsed clock for tick-only retention")
        return
    if (
        type(seconds) is not float
        or not isfinite(seconds)
        or seconds < 0
        or state.last_seconds is None
        or seconds < state.last_seconds
    ):
        raise ValueError("elapsed retention clock unavailable, invalid or backwards")
    for _, anchor in owner.declaration_seconds:
        _require_unexpired(anchor, limit, seconds)
    if state.auxiliary_started_at is not None:
        _require_unexpired(state.auxiliary_started_at, limit, seconds)
