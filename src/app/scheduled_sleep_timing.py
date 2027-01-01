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
from src.core.sleep_phase_timing import SleepPhaseTiming


SleepStage = Literal["attempt", "snapshot", "guard_pre", "core", "guard_post", "restore"]
SleepPhase = Literal["split", "prune", "homeostasis", "replay"]


@dataclass(frozen=True)
class SleepInterval:
    """One executed operation, including an operation that raised."""

    stage: SleepStage
    elapsed_ns: int | None
    raised: bool


@dataclass(frozen=True)
class SleepPhaseInterval:
    """One reached native phase inside the inclusive core call."""

    stage: SleepPhase
    elapsed_ns: int | None
    raised: bool


@dataclass(frozen=True)
class SleepAttemptTiming:
    """An inclusive attempt. Native phases, when present, overlap the core stage."""

    global_epoch: int
    attempt: SleepInterval
    stages: tuple[SleepInterval, ...]
    phases: tuple[SleepPhaseInterval, ...] = ()


class _ObservedModel:
    """Delegate to the original model so the pinned runner still owns all decisions."""

    def __init__(
        self,
        model: CircadianPredictiveCodingNetwork,
        clock: Callable[[], int],
        profile_phases: bool,
    ) -> None:
        self._model = model
        self._clock = clock
        self._profile_phases = profile_phases
        self._last = 0
        self._after_core = False
        self.started_ns: int | None = None
        self.intervals: list[SleepInterval] = []
        self.phases: tuple[SleepPhaseInterval, ...] = ()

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

    def _phase_tick(self) -> int:
        # Share the attempt's last good tick across both sides of the core
        # boundary. The native timer treats a negative sample as missing.
        tick = self._tick()
        return -1 if tick is None else tick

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
        timer = SleepPhaseTiming(self._phase_tick) if self._profile_phases else None
        if timer is not None:
            kwargs["phase_timing"] = timer
        try:
            with self._measure("core"):
                result = self._model.sleep_event(**kwargs)
        finally:
            # A failed native operation also closes its interval. Keep only
            # scalar receipts, never the timer with its bound model adapter.
            if timer is not None:
                self.phases = tuple(
                    SleepPhaseInterval(
                        cast(SleepPhase, row["stage"]),
                        cast(int | None, row["elapsed_ns"]),
                        cast(bool, row["raised"]),
                    )
                    for row in timer.snapshot()
                )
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
            epoch, SleepInterval("attempt", elapsed, raised), tuple(self.intervals), self.phases
        )


class ScheduledSleepTiming:
    """Keep one receipt per attempt, optionally timing operations inside native sleep."""

    def __init__(
        self, clock: Callable[[], int] = perf_counter_ns, *, profile_phases: bool = False
    ) -> None:
        if not callable(clock):
            raise TypeError("scheduled sleep timing requires a callable nanosecond clock")
        if type(profile_phases) is not bool:
            raise TypeError("profile_phases must be a bool")
        self._clock = clock
        self._profile_phases = profile_phases
        self._attempts: list[SleepAttemptTiming] = []

    @property
    def attempts(self) -> tuple[SleepAttemptTiming, ...]:
        return tuple(self._attempts)

    def apply(
        self, *, model: CircadianPredictiveCodingNetwork, global_epoch: int, **kwargs: Any
    ) -> tuple[int, int, int]:
        """Forward the runner's keyword arguments and retain one receipt per due attempt."""
        observed = _ObservedModel(model, self._clock, self._profile_phases)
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
