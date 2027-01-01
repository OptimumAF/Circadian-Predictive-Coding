"""One interrupted port call per case. No evaluator, fitted weights or task construction."""

from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

from src.adapters import line_recovery_policy as recovery


CUE = (0.0, 1.0, 0.0)
REFUSAL = "recovery comparison already failed or is active"


class CatchingPort:
    """Return inert buffers even after catching an inner refusal."""

    def __init__(self, response: str):
        self.response = response
        self.calls: list[str] = []
        self.request: Callable[[], object] | None = None
        self.error = RuntimeError("port aborted after catching the nested refusal")

    def _interrupt(self) -> None:
        if self.request is None:
            return
        with pytest.raises(ValueError, match=REFUSAL):
            self.request()
        self.calls.append("caught")
        if self.response == "raise":
            raise self.error

    def reset(self):
        self.calls.append("reset")
        self._interrupt()
        if self.request is not None and self.response == "malformed":
            return None
        return np.zeros(8)

    def advance(self, observation, state):
        self.calls.append("advance")
        self._interrupt()
        if self.response == "malformed":
            return None
        return np.zeros(8), np.zeros(4)


def _ledger(factory):
    return (
        factory.reset_attempts,
        factory.reset_returns,
        factory.advance_attempts,
        factory.advance_returns,
        factory.score_attempts,
        factory.commands,
    )


@pytest.mark.parametrize("stage", ["reset", "advance"])
@pytest.mark.parametrize("response", ["valid", "malformed", "raise"])
def test_caught_reentry_should_spend_the_comparison_before_validating_or_scoring(
    monkeypatch, stage, response
):
    port = CatchingPort(response)
    factory = recovery.RecoveryPolicyFactory(port, np.zeros(5))
    sibling = factory()
    caller = None
    outer: Callable[[], object]
    if stage == "reset":
        # A factory call inside reset must also invalidate the earlier live callback.
        port.request = factory
        outer = factory
        expected_calls = ["reset", "reset", "caught"]
        expected = (2, 1 if response == "raise" else 2, 0, 0, 0, 0)
    else:
        caller = factory()
        port.request = partial(sibling, CUE)
        outer = partial(caller, CUE)
        expected_calls = ["reset", "reset", "advance", "caught"]
        expected = (2, 2, 1, 0 if response == "raise" else 1, 0, 0)

    def forbidden_vector(*args, **kwargs):
        pytest.fail("an invalidated comparison reached buffer admission")

    monkeypatch.setattr(recovery, "_vector", forbidden_vector)
    if response == "raise":
        with pytest.raises(RuntimeError) as error:
            outer()
        assert error.value is port.error
    else:
        with pytest.raises(ValueError, match=REFUSAL):
            outer()
    assert port.calls == expected_calls
    assert _ledger(factory) == expected

    # Every retry would now succeed at the port if either entry point reopened.
    port.request = None
    port.response = "valid"
    with pytest.raises(ValueError, match=REFUSAL):
        factory()
    with pytest.raises(ValueError, match=REFUSAL):
        sibling(CUE)
    if caller is not None:
        with pytest.raises(ValueError, match=REFUSAL):
            caller(CUE)
    assert port.calls == expected_calls
    assert _ledger(factory) == expected
