"""Accepted count-only histories for one invented prediction. No policy or simulator."""

import pytest

from src.core.action_fifo import FifoEvent, FifoReceipt, reconcile_fifo

_ID = "queue-7"


def _step(index: int, outcome: str = "returned") -> tuple[FifoEvent, ...]:
    return tuple(FifoEvent(kind, _ID, index) for kind in ("popped", "attempted", outcome))


def _prefix(size: int) -> tuple[FifoEvent, ...]:
    return (FifoEvent("predicted", _ID),) + tuple(
        event for index in range(size) for event in _step(index)
    )


def _check(
    events: tuple[FifoEvent, ...],
    status: str,
    *,
    generated: int = 50,
    popped: int,
    attempted: int,
    returned: int,
    refused: int = 0,
    failed_steps: int = 0,
    pending: int = 0,
    discarded: int = 0,
) -> None:
    receipt = reconcile_fifo(events)
    assert receipt == FifoReceipt(
        prediction_id=_ID,
        status=status,
        model_calls=1,
        generated=generated,
        popped=popped,
        attempted=attempted,
        returned=returned,
        refused=refused,
        failed_steps=failed_steps,
        pending=pending,
        discarded=discarded,
    )
    assert receipt.generated == receipt.popped + receipt.pending + receipt.discarded
    assert receipt.attempted == receipt.returned + receipt.failed_steps


@pytest.mark.parametrize(
    "size, status, pending", [(0, "pending", 50), (7, "pending", 43), (50, "exhausted", 0)]
)
def test_one_prediction_covers_the_entire_consumed_prefix(size, status, pending):
    _check(_prefix(size), status, popped=size, attempted=size, returned=size, pending=pending)


def test_failed_prediction_spends_one_call_without_a_queue():
    events = (FifoEvent("prediction_failed", _ID),)
    _check(events, "prediction_failed", generated=0, popped=0, attempted=0, returned=0)


@pytest.mark.parametrize("prefix, tail", [(0, 50), (7, 43)])
def test_refusal_before_pop_discards_the_refused_command_with_the_tail(prefix, tail):
    events = _prefix(prefix) + (FifoEvent("refused", _ID, prefix),)
    _check(
        events,
        "refused",
        popped=prefix,
        attempted=prefix,
        returned=prefix,
        refused=1,
        discarded=tail,
    )


@pytest.mark.parametrize("index, tail", [(0, 49), (49, 0)])
def test_failed_attempt_keeps_the_pop_and_discards_only_unpopped_entries(index, tail):
    events = _prefix(index) + _step(index, "step_failed")
    _check(
        events,
        "step_failed",
        popped=index + 1,
        attempted=index + 1,
        returned=index,
        failed_steps=1,
        discarded=tail,
    )


@pytest.mark.parametrize(
    "ending, count, tail", [("terminated", 7, 43), ("truncated", 7, 43), ("terminated", 50, 0)]
)
def test_terminal_return_counts_even_when_it_empties_the_queue(ending, count, tail):
    events = _prefix(count - 1) + _step(count - 1, ending)
    _check(events, ending, popped=count, attempted=count, returned=count, discarded=tail)


def test_reset_retires_the_pending_tail_without_another_pop_or_prediction():
    events = _prefix(7) + (FifoEvent("reset", _ID),)
    _check(events, "reset", popped=7, attempted=7, returned=7, discarded=43)
