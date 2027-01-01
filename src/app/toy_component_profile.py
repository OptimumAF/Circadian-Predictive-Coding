"""Optional CPU observations for one ordinary NumPy baseline invocation."""

from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from time import perf_counter_ns
from typing import Any, Literal, ParamSpec, TypeVar

from src.core.circadian_predictive_coding import (
    Array,
    CircadianPredictiveCodingNetwork,
    CircadianTrainResult,
    SleepEventResult,
)
from src.core.sleep_phase_timing import SleepPhaseTiming
from src.core.wake_phase_timing import WakePhaseTiming


_P = ParamSpec("_P")
_T = TypeVar("_T")


class _Clock:
    """Reject suspect boundaries without changing the observed operation."""

    def __init__(self, clock: Callable[[], int] | None):
        self.source = clock
        self._last_ns = 0

    @property
    def name(self) -> str | None:
        if self.source is None:
            return None
        return "perf_counter_ns" if self.source is perf_counter_ns else "injected_ns"

    def tick(self) -> int | None:
        if self.source is None:
            return None
        try:
            value = self.source()
        except Exception:
            return None
        if type(value) is not int or value < self._last_ns:
            return None
        self._last_ns = value
        return value

    @contextmanager
    def observe(self, row: dict[str, Any]) -> Iterator[None]:
        start = self.tick()
        try:
            yield
        except BaseException:
            row["raised"] = True
            raise
        else:
            row["raised"] = False
        finally:
            end = self.tick()
            row["elapsed_ns"] = None if start is None or end is None else end - start


class ToyComponentProfile:
    """Keep the inclusive experiment and per-model observations outside model state."""

    def __init__(
        self,
        clock: Callable[[], int] = perf_counter_ns,
        *,
        baseline_clock: Callable[[], int] | None = None,
        sleep_clock: Callable[[], int] | None = None,
        wake_clock: Callable[[], int] | None = None,
    ):
        self._clock = _Clock(clock)
        # Preserve the existing injected sequence, including the experiment end tick.
        if clock is perf_counter_ns:
            if baseline_clock is None:
                baseline_clock = perf_counter_ns
            if sleep_clock is None:
                sleep_clock = perf_counter_ns
            if wake_clock is None:
                wake_clock = perf_counter_ns
        self._baseline_clock = _Clock(baseline_clock)
        self._sleep_clock = _Clock(sleep_clock)
        self._wake_clock = _Clock(wake_clock)
        self._baseline_calls: list[dict[str, Any]] = []
        self._data_stages: list[dict[str, Any]] = []
        self._calls: list[dict[str, Any]] = []
        self._experiment: dict[str, Any] = {}

    @contextmanager
    def experiment(self) -> Iterator[None]:
        if self._experiment:
            raise ValueError("use a fresh component profile for each experiment")
        self._experiment["scope"] = "dataset through final reports"
        with self._clock.observe(self._experiment):
            yield

    def data_stage(
        self, stage: Literal["generate", "split"], operation: Callable[_P, _T]
    ) -> Callable[_P, _T]:
        """Time a single data operation without retaining its arguments or result."""

        def observed(*args: _P.args, **kwargs: _P.kwargs) -> _T:
            row: dict[str, Any] = {"stage": stage}
            self._data_stages.append(row)
            with self._clock.observe(row):
                return operation(*args, **kwargs)

        return observed

    def baseline_call(
        self,
        stage: Literal["backprop", "predictive_coding"],
        epoch: int,
        operation: Callable[_P, _T],
    ) -> Callable[_P, _T]:
        """Observe just the ordinary learner's epoch call in the runner's chosen order."""

        def observed(*args: _P.args, **kwargs: _P.kwargs) -> _T:
            row: dict[str, Any] = {"stage": stage, "epoch": epoch}
            self._baseline_calls.append(row)
            with self._baseline_clock.observe(row):
                return operation(*args, **kwargs)

        return observed

    def snapshot(self) -> dict[str, Any]:
        return {
            "clock": self._clock.name,
            "backend": "numpy_cpu_eager",
            "recompilations": None,
            "experiment": self._experiment.copy(),
            "data_stages": [row.copy() for row in self._data_stages],
            "baseline_clock": self._baseline_clock.name,
            "sleep_clock": self._sleep_clock.name,
            "wake_clock": self._wake_clock.name,
            "baseline_calls": [row.copy() for row in self._baseline_calls],
            "baseline_counts": dict(Counter(row["stage"] for row in self._baseline_calls)),
            "missing_baseline_intervals": sum(
                row.get("elapsed_ns") is None for row in self._baseline_calls
            ),
            "call_counts": dict(Counter(row["stage"] for row in self._calls)),
            "missing_call_intervals": sum(row.get("elapsed_ns") is None for row in self._calls),
            "calls": deepcopy(self._calls),
        }

    @contextmanager
    def observe(self, row: dict[str, Any]) -> Iterator[None]:
        self._calls.append(row)
        with self._clock.observe(row):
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
        clock = self._profile._wake_clock.source
        timing = None
        if clock is not None:
            if "phase_timing" in kwargs:
                raise ValueError("profile owns phase_timing for observed wake")
            timing = WakePhaseTiming(clock=clock)
            kwargs["phase_timing"] = timing
        self._epoch += 1
        row = self._call("wake")
        width = row["width_before"]
        row.update(
            wake_phases=[],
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
        try:
            with self._profile.observe(row):
                result = self._model.train_epoch(input_batch=input_batch, **kwargs)
        finally:
            # A rollback can restore model state while the reached phases still cost work.
            if timing is not None:
                row["wake_phases"] = timing.snapshot()
        row["width_after"] = self._model.hidden_dim
        return result

    def sleep_event(self, **kwargs: Any) -> SleepEventResult:
        clock = self._profile._sleep_clock.source
        timing = None
        if clock is not None:
            if "phase_timing" in kwargs:
                raise ValueError("profile owns phase_timing for observed sleep")
            timing = SleepPhaseTiming(clock=clock)
            kwargs["phase_timing"] = timing
        row = self._call("sleep")
        row.update(sleep_phases=[], replay_elapsed_ns=None)
        try:
            with self._profile.observe(row):
                result = self._model.sleep_event(**kwargs)
        finally:
            # Capture the reached prefix even when the native call rolls back and raises.
            if timing is not None:
                phases = timing.snapshot()
                row["sleep_phases"] = phases
                for phase in phases:
                    if phase["stage"] == "replay" and phase["raised"] is False:
                        row["replay_elapsed_ns"] = phase["elapsed_ns"]
        row["width_after"] = self._model.hidden_dim
        row["performed"] = result.performed
        row["splits"] = len(result.split_indices)
        row["prunes"] = len(result.pruned_indices)
        if result.telemetry is not None:
            row["replay_examples"] = result.telemetry.replay.applied_examples
            row["replay_updates"] = result.telemetry.replay.applied_updates
        return result
