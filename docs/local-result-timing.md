# Separate JSON encoding from local file output

The local result adapter can record how long it takes to save a completed
report. Pass a `ResultWriteTiming` collector to either pretty JSON writer.
Ordinary calls perform no observer clock reads. The collector stores only
stage names, durations and exception flags in memory. The saved report
keeps its existing contents and format.

```python
from src.infra.local_result_json import write_local_result_json
from src.infra.local_result_timing import ResultWriteTiming

timing = ResultWriteTiming()
try:
    write_local_result_json(completed_report, fresh_path, timing=timing)
finally:
    for write in timing.writes:
        print(write.writer, write.stages)
```

Use `write_local_json_payload(record, fresh_path, timing=timing)` for a
prepared mapping. Keep the collector local to a bounded sequence. Each
attempt appends a record, including failed attempts.

| Interval | Wall-clock scope |
| --- | --- |
| `writer` | Inclusive call from entering the observer through return or exception |
| `convert` | Recursive dataclass conversion via `asdict`, for dataclass calls only |
| `encode` | Pretty JSON string construction, including NumPy conversion and finite-number checks |
| `file` | Path construction, exclusive text open, terminal newline, UTF-8 output, buffering and close |

The writer interval includes the component intervals and observer overhead.
Adding them to the total would double count work. Keep this total separate
from any outer experiment clock and from training-step or device times.
The local file interval ends when the text stream closes. It cannot establish
physical disk latency, durable synchronization or atomic directory publication.
The [staged directory writer](atomic-artifact-publication.md) has a different
contract.

Read `elapsed_ns` as integer nanoseconds, including legitimate zeroes.
An ordinary clock exception, decreasing read, negative value or noninteger
leaves the affected interval's duration unknown (`None`). Other stages can
still have valid durations. The `raised` flag describes the operation itself.
Treat a missing stage as unattempted. For example, a nonfinite number can
fail encoding before any file is opened. An existing path fails in `file`
and preserves the existing bytes. A failure after creation can leave partial
output. Inspect it before considering a fresh destination.

Use `python -m pytest -q tests/test_local_result_timing.py` for scripted
clock, byte-parity and file-failure controls.
