"""Account for one invented prediction and its FIFO of 50 commands.

Pass a chronological tuple to reconcile_fifo. Start with FifoEvent("predicted",
"toy"), then append "popped", "attempted" and "returned" for each successful
zero-based slot under the same ID. Seven such slots cost one call and seven
steps, with 43 pending. See docs/action-fifo.md for refusal and closure.

Checks internal consistency of supplied events only. No policy, simulator,
actions, saved traces, work execution or inference of unrecorded outcomes.
"""

from dataclasses import dataclass


_WIDTH = 50
_RETURNS = ("returned", "terminated", "truncated")


@dataclass(frozen=True, slots=True)
class FifoEvent:
    """The prediction ID and zero-based index jointly identify a queued command."""

    kind: str
    prediction_id: str
    index: int | None = None


@dataclass(frozen=True, slots=True)
class FifoReceipt:
    """Counts at one completed boundary, including any closed but unused tail."""

    prediction_id: str
    status: str
    model_calls: int
    generated: int
    popped: int
    attempted: int
    returned: int
    refused: int
    failed_steps: int
    pending: int
    discarded: int


def _check_event(event: FifoEvent) -> None:
    if type(event) is not FifoEvent or type(event.kind) is not str:
        raise ValueError("expected an exact FIFO event and label")
    name = event.prediction_id
    if (
        type(name) is not str
        or not 1 <= len(name) <= 64
        or not name.isascii()
        or not name.isprintable()
        or name != name.strip()
    ):
        raise ValueError("prediction identity requires 1..64 trimmed printable ASCII characters")
    if event.index is not None and (type(event.index) is not int or not 0 <= event.index < _WIDTH):
        raise ValueError("FIFO slot must be an exact integer from 0 through 49")


def reconcile_fifo(events: tuple[FifoEvent, ...]) -> FifoReceipt:
    """Reconcile one prediction attempt and a prefix ending between steps or at closure."""
    if type(events) is not tuple or not 1 <= len(events) <= 1 + 3 * _WIDTH:
        raise ValueError("expected a bounded nonempty tuple of FIFO events")
    for event in events:
        _check_event(event)
        if event.prediction_id != events[0].prediction_id:
            raise ValueError("prediction identity changed within one FIFO")
    first = events[0]
    if first.index is not None or first.kind not in ("predicted", "prediction_failed"):
        raise ValueError("begin with one prediction outcome without a command index")

    generated = _WIDTH if first.kind == "predicted" else 0
    status = "pending" if generated else "prediction_failed"
    popped = attempted = returned = refused = failed_steps = 0
    for event in events[1:]:
        if status != "pending":
            raise ValueError("cannot continue a closed FIFO")
        if popped == attempted == returned:
            # Refusal keeps the current slot in the discarded tail. Reset has no slot.
            if event.kind == "reset" and event.index is None:
                status = "reset"
                continue
            if event.index != popped or event.kind not in ("popped", "refused"):
                raise ValueError("expected the next FIFO slot or a reset")
            if event.kind == "refused":
                status = "refused"
                refused = 1
            else:
                popped += 1
        elif attempted < popped:
            if event.index != attempted or event.kind != "attempted":
                raise ValueError("popped command requires its own step attempt")
            attempted += 1
        else:
            if event.index != returned:
                raise ValueError("completion differs from the attempted slot")
            if event.kind == "step_failed":
                status = "step_failed"
                failed_steps = 1
            elif event.kind in _RETURNS:
                returned += 1
                if event.kind != "returned":
                    status = event.kind
                elif returned == _WIDTH:
                    status = "exhausted"
            else:
                raise ValueError("expected a simulator return or step failure")

    if popped != attempted or attempted != returned + failed_steps:
        raise ValueError("unfinished command at end of trace")
    tail = generated - popped
    return FifoReceipt(
        prediction_id=first.prediction_id,
        status=status,
        model_calls=1,
        generated=generated,
        popped=popped,
        attempted=attempted,
        returned=returned,
        refused=refused,
        failed_steps=failed_steps,
        pending=tail if status == "pending" else 0,
        discarded=0 if status == "pending" else tail,
    )
