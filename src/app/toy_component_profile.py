"""Optional CPU observations for one ordinary NumPy baseline invocation."""

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from time import perf_counter_ns
from typing import Any, Literal, ParamSpec, TypeVar

from src.core.circadian_predictive_coding import (
    Array,
    CircadianPredictiveCodingNetwork,
    CircadianTrainResult,
    SleepEventResult,
)


_P = ParamSpec("_P")
_T = TypeVar("_T")


class ToyComponentProfile:
    """Keep the inclusive experiment and nested CPC calls outside all model state."""

    def __init__(self, clock: Callable[[], int] = perf_counter_ns):
        self._clock = clock
        self._last_ns = 0
        self._data_stages: list[dict[str, Any]] = []
        self._calls: list[dict[str, Any]] = []
        self._experiment: dict[str, Any] = {}

    def _tick(self) -> int | None:
        try:
            value = self._clock()
        except Exception:
            return None
        if type(value) is not int or value < self._last_ns:
            return None
        self._last_ns = value
        return value

    @contextmanager
    def _observe(self, row: dict[str, Any]) -> Iterator[None]:
        start = self._tick()
        try:
            yield
        except BaseException:
            row["raised"] = True
            raise
        else:
            row["raised"] = False
        finally:
            end = self._tick()
            row["elapsed_ns"] = None if start is None or end is None else end - start

    @contextmanager
    def experiment(self) -> Iterator[None]:
        if self._experiment:
            raise ValueError("use a fresh component profile for each experiment")
        self._experiment["scope"] = "dataset through final reports"
        with self._observe(self._experiment):
            yield

    def data_stage(
        self, stage: Literal["generate", "split"], operation: Callable[_P, _T]
    ) -> Callable[_P, _T]:
        """Time a single data operation without retaining its arguments or result."""

        def observed(*args: _P.args, **kwargs: _P.kwargs) -> _T:
            row: dict[str, Any] = {"stage": stage}
            self._data_stages.append(row)
            with self._observe(row):
                return operation(*args, **kwargs)

        return observed

    def snapshot(self) -> dict[str, Any]:
        return {
            "clock": "perf_counter_ns" if self._clock is perf_counter_ns else "injected_ns",
            "backend": "numpy_cpu_eager",
            "recompilations": None,
            "experiment": self._experiment.copy(),
            "data_stages": [row.copy() for row in self._data_stages],
            "call_counts": dict(Counter(row["stage"] for row in self._calls)),
            "missing_call_intervals": sum(row.get("elapsed_ns") is None for row in self._calls),
            "calls": [row.copy() for row in self._calls],
        }

    @contextmanager
    def observe(self, row: dict[str, Any]) -> Iterator[None]:
        self._calls.append(row)
        with self._observe(row):
            yield


class ProfiledCircadianCalls:
    """Delegate training calls directly without changing the native model or its type."""

    def __init__(self, profile: ToyComponentProfile, model: CircadianPredictiveCodingNetwork):
        self._profile = profile
        self._model = model
        self._wake_width: int | None = None
        self._epoch = 0

    def _call(self, stage: str) -> dict[str, Any]:
        return {
            "stage": stage,
            "epoch": self._epoch,
            "width_before": self._model.hidden_dim,
            "weight_dtype": str(self._model.weight_input_hidden.dtype),
        }

    def train_epoch(self, *, input_batch: Array, **kwargs: Any) -> CircadianTrainResult:
        self._epoch += 1
        row = self._call("wake")
        width = row["width_before"]
        row.update(
            batch_rows=int(input_batch.shape[0]),
            input_columns=int(input_batch.shape[1]),
            input_dtype=str(input_batch.dtype),
            previous_wake_width=self._wake_width,
            width_changed_since_wake=None
            if self._wake_width is None
            else self._wake_width != width,
            inference_steps=kwargs["inference_steps"],
        )
        self._wake_width = width
        with self._profile.observe(row):
            result = self._model.train_epoch(input_batch=input_batch, **kwargs)
        row["width_after"] = self._model.hidden_dim
        return result

    def sleep_event(self, **kwargs: Any) -> SleepEventResult:
        row = self._call("sleep")
        with self._profile.observe(row):
            result = self._model.sleep_event(**kwargs)
        row["width_after"] = self._model.hidden_dim
        row["performed"] = result.performed
        row["splits"] = len(result.split_indices)
        row["prunes"] = len(result.pruned_indices)
        row["replay_elapsed_ns"] = None
        if result.telemetry is not None:
            row["replay_examples"] = result.telemetry.replay.applied_examples
            row["replay_updates"] = result.telemetry.replay.applied_updates
        return result
