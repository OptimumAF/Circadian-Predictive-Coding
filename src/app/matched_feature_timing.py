"""Opt-in, single-role timing for a frozen feature bank."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from time import perf_counter_ns
from typing import Any

from src.shared.torch_runtime import sync_device


_END = object()


def _payload_bytes(tensor: Any) -> int:
    return int(tensor.numel() * tensor.element_size())


def _storage_dtype(tensor: Any) -> str | None:
    dtype = getattr(tensor, "dtype", None)
    return None if dtype is None else str(dtype)


@dataclass
class _Stage:
    attempts: int = 0
    returns: int = 0
    raised: int = 0
    exhausted: int = 0
    inclusive_ns: int = 0
    timing_errors: int = 0


class FeatureTiming:
    """Keep one inclusive role total and nested stage totals, with no tensor references."""

    def __init__(self, clock: Callable[[], int] = perf_counter_ns) -> None:
        if not callable(clock):
            raise TypeError("feature timing requires a callable nanosecond clock")
        self._clock = clock
        self._last = 0
        self._used = False
        self._stages = {
            name: _Stage()
            for name in ("role", "iterator", "load", "transfer", "forward", "return_cpu")
        }
        self._batches = 0
        self._examples = 0
        self._input_bytes = 0
        self._feature_bytes = 0
        self._label_bytes = 0
        self._batch_dtypes: list[dict[str, str | None]] = []

    def snapshot(self) -> dict[str, Any]:
        return {
            "stages": {name: asdict(stage) for name, stage in self._stages.items()},
            "batches": self._batches,
            "examples": self._examples,
            "input_bytes": self._input_bytes,
            "feature_bytes": self._feature_bytes,
            "label_bytes": self._label_bytes,
            "batch_dtypes": [row.copy() for row in self._batch_dtypes],
        }

    def _boundary(self, stage: _Stage, sync: Callable[[], None] | None) -> int:
        try:
            if sync is not None:
                sync()
            tick = self._clock()
            if type(tick) is not int or tick < self._last:
                raise ValueError("feature clock requires nonnegative, nondecreasing integer ns")
            self._last = tick
            return tick
        except BaseException:
            stage.timing_errors += 1
            raise

    def _measure(
        self, name: str, operation: Callable[[], Any], sync: Callable[[], None] | None = None
    ) -> Any:
        stage = self._stages[name]
        start = self._boundary(stage, sync)
        stage.attempts += 1
        failed = False
        try:
            value = operation()
        except BaseException:
            stage.raised += 1
            failed = True
            raise
        else:
            if value is _END:
                stage.exhausted += 1
            else:
                stage.returns += 1
            return value
        finally:
            try:
                stage.inclusive_ns += self._boundary(stage, sync) - start
            except BaseException:
                # Why: a secondary observation failure must preserve the original exception.
                if not failed:
                    raise

    def materialize(
        self, torch: Any, backbone: Any, loader: Any, device: Any
    ) -> tuple[tuple[Any, Any], ...]:
        """Observe one role inside the caller's seeded RNG scope."""
        if self._used:
            raise ValueError("feature timing is limited to one data role")
        self._used = True

        def sync() -> None:
            sync_device(torch, device)

        def process(images: Any, labels: Any) -> tuple[Any, Any]:
            inputs = self._measure("transfer", lambda: images.to(device), sync)
            output = self._measure("forward", lambda: backbone(inputs), sync)
            return self._measure(
                "return_cpu",
                lambda: (
                    output.detach().cpu().contiguous(),
                    labels.detach().cpu().contiguous(),
                ),
                sync,
            )

        def collect() -> tuple[tuple[Any, Any], ...]:
            batches = []
            with torch.no_grad():
                iterator = self._measure("iterator", lambda: iter(loader))
                while True:
                    pair = self._measure("load", lambda: next(iterator, _END))
                    if pair is _END:
                        break
                    images, labels = pair
                    features, targets = process(images, labels)
                    # Why: keep all work counts on the same completed batch prefix.
                    count = int(targets.shape[0])
                    sizes = tuple(_payload_bytes(t) for t in (images, features, targets))
                    dtypes = {
                        "input": _storage_dtype(images),
                        "feature": _storage_dtype(features),
                        "target": _storage_dtype(targets),
                    }
                    batches.append((features, targets))
                    self._batch_dtypes.append(dtypes)
                    self._batches += 1
                    self._examples += count
                    self._input_bytes += sizes[0]
                    self._feature_bytes += sizes[1]
                    self._label_bytes += sizes[2]
            if not batches:
                raise ValueError("A fixed-feature data role has no batches.")
            return tuple(batches)

        return self._measure("role", collect, sync)
