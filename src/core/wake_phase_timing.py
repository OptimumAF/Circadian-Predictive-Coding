"""Scalar wall intervals for one synchronous wake call, outside model state."""

from collections.abc import Callable
from time import perf_counter_ns
from typing import Literal

_Stage = Literal["relaxation", "update", "bookkeeping"]
_Row = dict[str, str | bool | int | None]


class WakePhaseTiming:
    """Observe reached phases of a single training step with a trusted clock."""

    def __init__(self, clock: Callable[[], int] = perf_counter_ns) -> None:
        self._clock = clock
        self._claimed = False
        self._last_ns = 0
        self._active: tuple[_Stage, int | None] | None = None
        self._rows: list[_Row] = []

    def snapshot(self) -> list[_Row]:
        """Return independent copies of closed intervals, including failures."""
        return [row.copy() for row in self._rows]

    def _claim(self) -> None:
        if self._claimed or self._active is not None or self._rows:
            raise ValueError("use a fresh timer for each wake call")
        self._claimed = True

    def _tick(self) -> int | None:
        try:
            value = self._clock()
        except Exception:
            return None
        if type(value) is not int or value < self._last_ns:
            return None
        self._last_ns = value
        return value

    def _close(self, end: int | None, raised: bool) -> None:
        if self._active is not None:
            stage, start = self._active
            elapsed = None if start is None or end is None else end - start
            self._rows.append({"stage": stage, "elapsed_ns": elapsed, "raised": raised})
            self._active = None

    def _start(self, stage: _Stage) -> None:
        # One transition tick belongs to both intervals, even when it is missing.
        boundary = self._tick()
        self._close(boundary, raised=False)
        self._active = (stage, boundary)

    def _finish(self, raised: bool) -> None:
        if self._active is not None:
            self._close(self._tick(), raised)
