"""Sleep interval contracts using only inert calls and invented scalar ticks."""

from typing import Any, Literal

import pytest

from src.core.sleep_phase_timing import SleepPhaseTiming


Stage = Literal["split", "prune", "homeostasis", "replay"]
STAGES: tuple[Stage, ...] = ("split", "prune", "homeostasis", "replay")


class Script:
    """Count every attempted read, including exhausted or failed ones."""

    def __init__(self, *ticks: Any):
        self.ticks = iter(ticks)
        self.events: list[str] = []

    def __call__(self) -> int:
        self.events.append("read")
        tick = next(self.ticks)
        if isinstance(tick, Exception):
            raise tick
        return tick


class DerivedInt(int):
    pass


def test_claim_consumes_even_an_unused_timer_without_touching_the_clock():
    clock = Script()
    timer = SleepPhaseTiming(clock=clock)
    timer._claim()
    with pytest.raises(ValueError, match="fresh"):
        timer._claim()
    assert clock.events == []
    assert timer.snapshot() == []


def test_forward_calls_once_and_publish_only_completed_scalar_rows():
    clock = Script(0, 0, 10, 17, 17, 24, 2**80, 2**80 + 3)
    timer = SleepPhaseTiming(clock=clock)
    timer._claim()
    token = object()
    reply = object()

    def operation(argument, /, *, label):
        assert argument is token
        assert len(timer.snapshot()) == clock.events.count("read") // 2
        clock.events.append(label)
        return reply

    for stage in STAGES:
        wrapped = timer._wrap(stage, operation)
        assert wrapped(token, label=stage) is reply
    expected = [
        {"stage": "split", "elapsed_ns": 0, "raised": False},
        {"stage": "prune", "elapsed_ns": 7, "raised": False},
        {"stage": "homeostasis", "elapsed_ns": 7, "raised": False},
        {"stage": "replay", "elapsed_ns": 3, "raised": False},
    ]
    assert clock.events == [event for row in expected for event in ("read", row["stage"], "read")]
    snapshot = timer.snapshot()
    assert snapshot == expected
    snapshot[0]["elapsed_ns"] = 9
    snapshot.clear()
    with pytest.raises(ValueError, match="fresh"):
        timer._claim()
    assert timer.snapshot() == expected
    assert clock.events.count("read") == 8


@pytest.mark.parametrize(
    "bad",
    [False, True, -1, 0.0, float("nan"), float("inf"), DerivedInt(0), None, RuntimeError("clock")],
)
@pytest.mark.parametrize("boundary", ["start", "end"])
def test_bad_boundary_is_missing_even_when_an_integer_conversion_would_fit(bad, boundary):
    clock = Script(bad, 3) if boundary == "start" else Script(0, bad)
    timer = SleepPhaseTiming(clock=clock)
    timer._claim()

    def inert():
        clock.events.append("operation")
        return False

    assert timer._wrap("replay", inert)() is False
    assert timer.snapshot() == [{"stage": "replay", "elapsed_ns": None, "raised": False}]
    assert clock.events == ["read", "operation", "read"]


def test_regressions_leave_the_last_valid_tick_as_the_next_floor():
    # The accepted start of 7 outlives the bad end. A valid end of 12 still
    # advances the floor after a bad start. The final exact tie recovers.
    clock = Script(7, 6, 6, 12, 11, 13, 13, 13)
    timer = SleepPhaseTiming(clock=clock)
    timer._claim()
    for stage in STAGES:
        timer._wrap(stage, lambda: None)()
    assert [row["elapsed_ns"] for row in timer.snapshot()] == [None, None, None, 0]
    assert clock.events == ["read"] * 8


class Interrupted(BaseException):
    """The observer must propagate even a non-Exception failure unchanged."""


@pytest.mark.parametrize(
    "ticks,elapsed",
    [
        ((7, 10), 3),
        ((7, OSError("unavailable")), None),
        ((ValueError("bad start"), RuntimeError("bad end")), None),
    ],
)
def test_raised_operation_keeps_identity_and_prior_rows_with_faulty_or_valid_clock(ticks, elapsed):
    clock = Script(2, 4, *ticks)
    timer = SleepPhaseTiming(clock=clock)
    timer._claim()
    original = Interrupted("sentinel")

    def refuse():
        clock.events.append("refuse")
        raise original

    assert timer._wrap("split", lambda: None)() is None
    earlier = timer.snapshot()
    with pytest.raises(Interrupted) as raised:
        timer._wrap("replay", refuse)()
    assert raised.value is original
    assert clock.events == ["read", "read", "read", "refuse", "read"]
    assert earlier == [{"stage": "split", "elapsed_ns": 2, "raised": False}]
    assert timer.snapshot() == [
        *earlier,
        {"stage": "replay", "elapsed_ns": elapsed, "raised": True},
    ]
