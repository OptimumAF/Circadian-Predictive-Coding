"""Invented FIFO event refusals at prediction and physical step boundaries."""

import pytest

from src.core.action_fifo import FifoEvent, reconcile_fifo

_PREDICTED = FifoEvent("predicted", "one")
_POP = FifoEvent("popped", "one", 0)
_ATTEMPT = FifoEvent("attempted", "one", 0)
_RETURN = FifoEvent("returned", "one", 0)


@pytest.mark.parametrize(
    "events",
    [
        pytest.param((), id="missing-prediction"),
        pytest.param([_PREDICTED], id="mutable-history"),
        pytest.param((FifoEvent("predicted", " one"),), id="untrimmed-id"),
        pytest.param(
            (_PREDICTED, _POP, FifoEvent("attempted", "one", False), _RETURN),
            id="bool-must-not-identify-slot-zero",
        ),
        pytest.param(
            (_PREDICTED, _POP, _ATTEMPT, FifoEvent("returned", "two", 0)),
            id="return-from-different-prediction",
        ),
        pytest.param(
            (_PREDICTED, _POP, _ATTEMPT, _RETURN, FifoEvent("refused", "one", 2)),
            id="skipped-fifo-head",
        ),
        pytest.param(
            (_PREDICTED, _POP, FifoEvent("refused", "one", 0)),
            id="refusal-after-pop",
        ),
        pytest.param((_PREDICTED, _POP, _RETURN), id="return-without-attempt"),
        pytest.param((_PREDICTED, _POP, _ATTEMPT), id="unresolved-attempt"),
        pytest.param((FifoEvent("prediction_failed", "one"), _PREDICTED), id="retry-prediction"),
        pytest.param(
            (
                _PREDICTED,
                _POP,
                _ATTEMPT,
                FifoEvent("step_failed", "one", 0),
                _ATTEMPT,
                _RETURN,
            ),
            id="retry-failed-step",
        ),
        pytest.param(
            (
                _PREDICTED,
                _POP,
                _ATTEMPT,
                FifoEvent("terminated", "one", 0),
                FifoEvent("reset", "one"),
            ),
            id="reset-after-terminal-return",
        ),
    ],
)
def test_refuse_malformed_or_impossible_fifo_history(events):
    with pytest.raises(ValueError):
        reconcile_fifo(events)
