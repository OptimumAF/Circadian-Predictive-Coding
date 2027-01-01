# Serve fixed arrivals during shadow updates

[ScheduledReader](../src/app/scheduled_serving.py) runs one serial reader
on the existing [shared prediction path](../src/app/resource_sharing.py).
A writer can train or guard the shadow on its own schedule. Reader arrivals
depend only on one monotonic origin and period. A slow request leaves later
requests queued at their original due times. The reader stores one row per
attempt and generates future due times arithmetically, without a queue of
payload copies.

## Why schedule independently

The [mixed-feedback pair](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/726)
established delayed updates, repeated refusals and recovery. The native
start signal preceded each shared read, yet none of the 384 measured
requests intersected a native update. The
[pressure run](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/743)
observed reader progress through sustained refusal pressure, with the
admitted wake after pressure. Starting the next request on return leaves
no record of arrivals missed while busy.

[Guarded handoffs](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/550)
and [corruption during service](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/255)
also have separate evidence. The reader supplies one component for a
future integrated [R7.7 simulation](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/26).
It guarantees neither actual overlap nor good latency.

## Integration boundary

1. Set an absolute origin and stop using the same nanosecond clock as the
   [native observer](../src/app/live_serving_measurement.py). The default
   is `perf_counter_ns`. Declare a positive period, response budget and
   1–4,096 requests. The final due time must precede the stop. The span
   from both the schedule origin and reader entry to the stop is bounded
   by one hour. A late reader retains the original arrival times.
2. Construct one `ScheduledReader(ArrivalSchedule(origin_ns, period_ns,
   count, response_budget_ns, stop_ns))`. On a dedicated caller-owned
   worker call `reader.run(shared, features, verify=check)` once. The
   reader invokes `shared.predict(features)` through the real gate.
   Keep features stable. The callback receives the zero-based slot index
   and detached versioned prediction. Check the served version and output
   against the permitted generations and return exactly `True` on success.
   The ledger retains versions up to 256 characters and no prediction arrays.
3. The caller owns writer limits, readiness, cancellation, timeouts and
   joins. On either worker's failure stop both and preserve their ledgers.
   `reader.cancel()` wakes an idle reader. An in-flight prediction or check
   can overrun the stop. Cancellation cannot preempt it. Keep any live
   worker or unknown work explicit. Never retry a spent schedule.
4. On `ScheduledServingIncomplete`, keep `reads`, `schedule` and
   `unattempted`. A returned prediction can fail verification or cross the
   absolute stop. A missing end timestamp means the closing clock failed.
   Even if the last slot was attempted, an incomplete reader has no summary.
5. Only after both workers finish and all writer calls are reconciled, pass
   the complete tuple of up to 4,096 sequential native intervals to
   `reader.summarize(observer.calls)`. Retain the original schedule,
   returned rows, native intervals and writer receipts. The component
   checks interval order and completion. The owner must establish that the
   writer history is complete and uses the same clock.

## Interpret the measurements

For slot i, due time is `origin_ns + i × period_ns`. Start delay is start
minus due, service is end minus start, and response is end minus due.
Verification runs after the timed prediction and can delay the next slot.
A response strictly over budget counts as a miss and remains in the
distribution. The absolute stop is a separate hard admission boundary.

Each summary uses nearest-rank p50, p95 and p99 plus maximum. The overlap
population includes each request once when its service interval and a
completed native call share positive duration. Waiting in the queue,
touching endpoints and zero-length intervals do not count. A request can
cross multiple writer blocks. Empty populations carry count zero and
unavailable quantiles.

The [scripted controls](../tests/test_scheduled_serving.py) use an
invented actor, fake clock and waiter. Run them with
`python -B -m pytest -p no:cacheprovider tests/test_scheduled_serving.py`.
They provide no long-run utility, memory, recovery or latency measurement.
