"""Opt-in CPU intervals around one runner's scheduled NumPy sleep calls.

The collector retains scalar observations across retries. It owns no model,
checkpoint, guard data or scheduling policy.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any, Literal, cast

from src.app.continual_shift_benchmark import _apply_scheduled_sleep
from src.core.circadian_predictive_coding import (
    CircadianNetworkSnapshot,
    CircadianPredictiveCodingNetwork,
    SleepEventResult,
)


SleepStage = Literal["attempt", "snapshot", "guard_pre", "core", "guard_post", "restore"]


@dataclass(frozen=True)
class SleepInterval:
    """One executed operation, including an operation that raised."""

    stage: SleepStage
    elapsed_ns: int | None
    raised: bool


@dataclass(frozen=True)
class SleepAttemptTiming:
    """An inclusive attempt and the nested calls in completion order."""

    global_epoch: int
    attempt: SleepInterval
    stages: tuple[SleepInterval, ...]


class _ObservedModel:
    """Delegate to the original model so the pinned runner still owns all decisions."""

    def __init__(self, model: CircadianPredictiveCodingNetwork, clock: Callable[[], int]) -> None:
        self._model = model
        self._clock = clock
        self._last = 0
        self._after_core = False
        self.started_ns: int | None = None
        self.intervals: list[SleepInterval] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def _tick(self) -> int | None:
        # Why this: a failed clock read must never convert a committed change
        # into a retry or hide a restored training error.
        try:
            tick = self._clock()
        except Exception:
            return None
        if type(tick) is not int or tick < self._last:
            return None
        self._last = tick
        return tick

    @contextmanager
    def _measure(self, stage: SleepStage) -> Iterator[None]:
        # Why this: the runner alone decides which calls are due. Begin on
        # its first snapshot or core call, keeping schedule misses unobserved.
        if not self.intervals:
            self.started_ns = self._tick()
        start = self._tick()
        raised = True
        try:
            yield
            raised = False
        finally:
            end = self._tick()
            elapsed = end - start if start is not None and end is not None else None
            self.intervals.append(SleepInterval(stage, elapsed, raised))

    def snapshot_state(self) -> CircadianNetworkSnapshot:
        with self._measure("snapshot"):
            return self._model.snapshot_state()

    def compute_accuracy(self, inputs: Any, targets: Any) -> float:
        with self._measure("guard_post" if self._after_core else "guard_pre"):
            return self._model.compute_accuracy(inputs, targets)

    def sleep_event(self, **kwargs: Any) -> SleepEventResult:
        with self._measure("core"):
            result = self._model.sleep_event(**kwargs)
        self._after_core = True
        return result

    def restore_state(self, saved: CircadianNetworkSnapshot) -> None:
        with self._measure("restore"):
            self._model.restore_state(saved)

    def finish(self, epoch: int, raised: bool) -> SleepAttemptTiming:
        end = self._tick()
        start = self.started_ns
        elapsed = end - start if start is not None and end is not None else None
        return SleepAttemptTiming(
            epoch, SleepInterval("attempt", elapsed, raised), tuple(self.intervals)
        )


class ScheduledSleepTiming:
    """Collect one record per attempted call, including failed attempts."""

    def __init__(self, clock: Callable[[], int] = perf_counter_ns) -> None:
        if not callable(clock):
            raise TypeError("scheduled sleep timing requires a callable nanosecond clock")
        self._clock = clock
        self._attempts: list[SleepAttemptTiming] = []

    @property
    def attempts(self) -> tuple[SleepAttemptTiming, ...]:
        return tuple(self._attempts)

    def apply(
        self, *, model: CircadianPredictiveCodingNetwork, global_epoch: int, **kwargs: Any
    ) -> tuple[int, int, int]:
        """Forward the runner's keyword arguments and retain one receipt per due attempt."""
        observed = _ObservedModel(model, self._clock)
        raised = True
        try:
            # The runner takes the concrete class, but uses only its delegated
            # methods. The real model remains the owner of snapshots and updates.
            counts = _apply_scheduled_sleep(
                model=cast(CircadianPredictiveCodingNetwork, observed),
                global_epoch=global_epoch,
                **kwargs,
            )
            raised = False
            return counts
        finally:
            if observed.intervals:
                self._attempts.append(observed.finish(global_epoch, raised))
