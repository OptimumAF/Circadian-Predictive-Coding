"""In-memory wall intervals for the exclusive local JSON writer.

The collector owns only a nanosecond clock and scalar observations. It has
no access to result values, destinations, scientific receipts or output files.
"""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Literal


WriteStage = Literal["convert", "encode", "file"]
StageTimer = Callable[[WriteStage], AbstractContextManager[None]]


@dataclass(frozen=True)
class WriteInterval:
    """A failed boundary read leaves the duration unknown while preserving the outcome."""

    stage: WriteStage | Literal["writer"]
    elapsed_ns: int | None
    raised: bool


@dataclass(frozen=True)
class ResultWrite:
    """One overall wall interval with its nested operations in completion order."""

    writer: WriteInterval
    stages: tuple[WriteInterval, ...]


class ResultWriteTiming:
    """Collect one immutable record per attempted local result write."""

    def __init__(self, clock: Callable[[], int] = perf_counter_ns) -> None:
        if not callable(clock):
            raise TypeError("result timing requires a callable nanosecond clock")
        self._clock = clock
        self._writes: list[ResultWrite] = []

    @property
    def writes(self) -> tuple[ResultWrite, ...]:
        return tuple(self._writes)

    @contextmanager
    def observe(self) -> Iterator[StageTimer]:
        stages: list[WriteInterval] = []
        last = 0

        def tick() -> int | None:
            nonlocal last
            # Why this: a broken clock should never hide the original I/O error
            # or make an already committed write look retryable.
            try:
                value = self._clock()
            except Exception:
                return None
            if type(value) is not int or value < last:
                return None
            last = value
            return value

        @contextmanager
        def measure(stage: WriteStage | Literal["writer"]) -> Iterator[None]:
            start = tick()
            raised = True
            try:
                yield
                raised = False
            finally:
                end = tick()
                elapsed = end - start if start is not None and end is not None else None
                stages.append(WriteInterval(stage, elapsed, raised))

        try:
            with measure("writer"):
                yield measure
        finally:
            *nested, total = stages
            self._writes.append(ResultWrite(total, tuple(nested)))


def observe_write(timing: ResultWriteTiming | None) -> AbstractContextManager[StageTimer]:
    """Keep clock reads out of the ordinary writer."""
    if timing is None:
        return nullcontext(lambda _: nullcontext())
    return timing.observe()
