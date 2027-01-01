# Keep arrival times across reader windows

[SegmentedReader](../src/app/segmented_serving.py) serves one FIFO of fixed
arrivals through the existing [shared prediction gate](../src/app/resource_sharing.py).
It rotates only the single-use [ScheduledReader](scheduled-serving.md). Each
window has the same monotonic clock, absolute stop, response budget, features
and runtime. A slow response at a boundary still charges every later request
from its original due time. A writer can run independently. The caller owns
the worker, shutdown, watchdog and writer ledger.

## Configure once

Use a validated `ArrivalSchedule` for the first window, the total slot count
and an ordered tuple of all permitted actor versions. The first window defines
the origin and nominal width. A shorter last window is allowed. The example
constructs a plan from caller-supplied integer nanoseconds.

```python
from src.app.scheduled_serving import ArrivalSchedule
from src.app.segmented_serving import SegmentPlan, SegmentedReader, SegmentedIncomplete

first = ArrivalSchedule(origin_ns, period_ns, width, response_budget_ns, stop_ns)
plan = SegmentPlan(first, total, ("initial", "candidate"))
reader = SegmentedReader(plan, clock=clock, wait=wait)
try:
    ledger = reader.run(shared, features, verify=verify)
except SegmentedIncomplete as error:
    ledger = error.ledger
    raise
```

- Use an absolute nonnegative 64-bit monotonic clock shared with the writer.
  Supply a waiter accepting the active cancellation event and the remaining
  nanoseconds. A wake before the due time refuses the request. The original
  one-hour horizon and strict stop apply across all windows. A deadline
  miss is a response **above** the budget and remains in the population.
- The plan admits up to eight windows of 1–4,096 reads each. Window origins
  are `first.origin_ns + offset * first.period_ns`. Later windows inherit the
  clock high water. Cancellation wakes the active waiter and covers later
  windows. An in-flight prediction can overrun the cooperative stop.
- Check each prediction with `verify(global_index, versioned_prediction)`.
  Require the version, expected response and applicable generation interval.
  Return exactly `True` for a match. The declared table has 1–16 unique actor
  identifiers of at most 256 characters. Rollback can reuse a version string.
  Reconcile stable generation intervals and complete snapshots separately.
- On failure retain `error.ledger`, the original cause, operational status and
  the external attempt record. A denied call still occupies a row. A verifier
  can cancel on the last row, leaving zero unattempted slots in a failed run.
  Only a normal return enables summary. Any incomplete writer, unjoined reader
  or missing caller evidence also blocks publication. Never respend a reader.

## Storage and audit

Keep `ledger.plan`, `ledger.packed`, `ledger.unexpected_version` and the outer
completion status together. The immutable byte string records each attempt
in order. Global index follows row position and the original plan reconstructs
the due timestamp. Each little-endian `<QQBB` record contains start, end, version
code and flags. End and version use zero placeholders when absent. Bits 0–3
mean closing timestamp available, prediction returned, verification passed
and terminal version outside the table. Version code zero means unavailable
or unexpected. Positive codes start at one in plan order. The sole unexpected
version resides in the terminal metadata. `ledger.reads()` decodes one global
`ScheduledRead` at a time. Preserve `ledger.unattempted` alongside the prefix.

The payload limit is 18 bytes × count, at most 589,824 bytes. Eight windows
of 4,000 slots need 576,000 bytes. Single-window object records are released
after packing. Final conversion briefly holds both mutable and immutable
buffers. The byte bound covers packed rows only. Separately budget the plan,
transient objects, exact quantile scratch, failure traces, summary indices,
writer history, output files and host memory. A caller persisting a ledger
must verify its schema and reconcile attempts independently on readback.

After both sides have joined, pass the complete tuple of up to 4,096 serial
`NativeCallTiming` intervals to `reader.summarize(calls)`. Supply one common
timebase and reconcile each returned native update externally. The reader
can check order and completion of supplied calls. It cannot detect a call
missing from that history.

The global summary sorts all individual delays, service spans and responses
for nearest-rank p50/p95/p99 and maximum. Missed and overlapping indices are
zero-based across every window. For each positive intersection, charge its
width once and count one intersecting pair. Each read and each native ordinal
appears once in its own population even if it intersects several intervals.
Zero-width intervals, shared endpoints and queueing alone have zero weight.
Overlapping service tails use the full duration of each affected request.
Empty tails have count zero and unavailable quantiles. Wall-time intersection
cannot establish simultaneous CPU progress or a latency guarantee.

The [14 scripted cases](../tests/test_segmented_serving.py) use logical ticks
and literal replies only. They include gate denial, a failed closing clock,
boundary drift, cancellation and an uneven final window. The development
procedure for a separately authorized check is
`python -B -m pytest -x -q -o addopts= -p no:cacheprovider tests/test_segmented_serving.py`.
Charge at most 24 synthetic prediction requests per process, including denials.
The original short feedback pilot and its allowance stay independent.
