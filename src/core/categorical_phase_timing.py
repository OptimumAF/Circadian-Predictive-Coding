"""Optional wall intervals for one detached CPU categorical proposal.

The owner supplies a trusted clock. Keep scalar attempts outside learner work
and counted diagnostics. No tensor dependency, authorization, study or IO.
"""

from collections.abc import Callable
from time import perf_counter_ns
from typing import Any, Literal, ParamSpec, TypeVar


_P = ParamSpec("_P")
_T = TypeVar("_T")
_Row = dict[str, str | bool | int | None]


class CategoricalPhaseTiming:
    """Observe one synchronous proposal. Never retain inputs, results or exceptions."""

    def __init__(
        self, clock: Callable[[], int] = perf_counter_ns, *, capture_metadata: bool = False
    ) -> None:
        if type(capture_metadata) is not bool:
            raise ValueError("capture_metadata must be a bool")
        self._capture_metadata = capture_metadata
        self._metadata: dict[str, str | int] | None = None
        self._clock = clock
        self._last_ns = 0
        self._claimed = False
        self._rows: list[_Row] = []

    def snapshot(self) -> list[_Row]:
        """Return independent copies of the completed or failed intervals."""
        return [row.copy() for row in self._rows]

    def metadata(self) -> dict[str, str | int] | None:
        """Return a copy of admitted storage details if requested, even after later failure."""
        return None if self._metadata is None else self._metadata.copy()

    def _record_metadata(self, features: Any, targets: Any, parameters: tuple[Any, ...]) -> None:
        # Admission guarantees one common parameter dtype and fixed matrix geometry.
        self._metadata = {
            "batch_rows": int(features.shape[0]),
            "input_width": int(features.shape[1]),
            "hidden_width": int(parameters[0].shape[1]),
            "classes": int(parameters[2].shape[1]),
            "feature_dtype": str(features.dtype),
            "parameter_dtype": str(parameters[0].dtype),
            "target_dtype": str(targets.dtype),
        }

    def _claim(self) -> None:
        if self._claimed:
            raise ValueError("use a fresh timer for each bounded categorical proposal")
        self._claimed = True

    def _tick(self) -> int | None:
        # A bad observation must never trigger a second proposal or hide a failure.
        try:
            value = self._clock()
        except Exception:
            return None
        if type(value) is not int or value < self._last_ns:
            return None
        self._last_ns = value
        return value

    def _wrap(
        self, stage: Literal["relaxation", "proposal"], operation: Callable[_P, _T]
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
