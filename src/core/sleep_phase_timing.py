"""Optional scalar wall intervals for one synchronous native sleep event."""

from collections.abc import Callable
from time import perf_counter_ns
from typing import Literal, ParamSpec, TypeVar


_P = ParamSpec("_P")
_T = TypeVar("_T")
_Row = dict[str, str | bool | int | None]


class SleepPhaseTiming:
    """Observe one synchronous sleep event. Never retain inputs, results or exceptions."""

    def __init__(self, clock: Callable[[], int] = perf_counter_ns) -> None:
        self._clock = clock
        self._last_ns = 0
        self._claimed = False
        self._rows: list[_Row] = []

    def snapshot(self) -> list[_Row]:
        """Return independent copies of the completed or failed intervals."""
        return [row.copy() for row in self._rows]

    def _claim(self) -> None:
        if self._claimed or self._rows:
            raise ValueError("use a fresh timer for each sleep event")
        self._claimed = True

    def _tick(self) -> int | None:
        # A bad sample leaves the last valid boundary in force across phases.
        try:
            value = self._clock()
        except Exception:
            return None
        if type(value) is not int or value < self._last_ns:
            return None
        self._last_ns = value
        return value

    def _wrap(
        self,
        stage: Literal["split", "prune", "homeostasis", "replay"],
        operation: Callable[_P, _T],
    ) -> Callable[_P, _T]:
        def observed(*args: _P.args, **kwargs: _P.kwargs) -> _T:
            raised = True
            start = self._tick()
            try:
                result = operation(*args, **kwargs)
                raised = False
                return result
            finally:
                end = self._tick()
                elapsed = None if start is None or end is None else end - start
                self._rows.append(dict(stage=stage, elapsed_ns=elapsed, raised=raised))

        return observed
