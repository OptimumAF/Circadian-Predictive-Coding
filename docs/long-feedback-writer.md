# R7.7 delayed feedback writer

[Writer](../scripts/long_feedback_writer.py) implements the single-writer side
of the [declared schedule](../scripts/long_feedback_schedule.py) for [#911](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/911).
It borrows the short window's axes, initial source, policy, guard batches,
phase transitions and detached readout checks. The [short pair](scheduled-feedback.md)
keeps its own protocol. The longer writer has no command-line entry point.
Execution needs a separate prospective pair budget and protocol.

## Pair handoff

1. Supply an empty arm ledger with a `name` of `clean` or `adverse`, the pair's
   started RSS monitor, the original absolute nanosecond deadline and a common
   monotonic pace to `Writer(row, memory, deadline, pace)`. The maximum remaining
   wall time is 700 s, RSS ceiling 256 MiB. Each arm owns one shadow and one
   serving actor. The two arms share the same pair deadline and monitor.
2. Call `origin = arm.prepare()` once before starting the reader. The initial
   digest, memory checkpoint and four-row fingerprint precede the 100 ms
   lead. `row["schedule"]` contains `origin_ns`, `period_ns`, `count`,
   `response_budget_ns` and absolute `stop_ns`. Route the single reader
   through `arm.shared` with `arm.query`. Verify each version's actual
   prediction against `arm.expected`. Set `arm.failed` on reader failure.
3. The pair owns cancellation and join. Call `arm._writer()` once. Record
   publication and rollback uncertainty using the complete commit and rollback
   phases. The time a slot was due can differ from the actual serving interval.
   Allow the reader to finish by +324 s and join by +326 s, subject to the common
   deadline. Preserve reader costs and errors independently on any failed path.
4. After a verified join, set `row["joined"] = True` and
   `row["live_worker"] = False`, take a post-join `arm._growth(512)` and call
   `arm.reconcile_writer()`. Use `arm.retain_writer()` for partial work even
   on failure. This preserves the pair's `prediction_calls.live` ledger.
   Native intervals come from `arm.observer.calls`, including unsuccessful
   attempts. Check reader completion, versions and overlap separately.
5. Take `handle = arm.detach_endpoints()` once after successful reconciliation.
   Release the arm, reader, callbacks and exception references before the next
   arm. The handle keeps the row, four states, original source, pair deadline,
   pace and budget. Its `publication` property exposes the receipt or `None`.
   Only after both joins may the pair use the existing four ordered endpoint
   calls, then `handle.retain_writer()` in cleanup. Each invocation verifies
   its snapshot digest and the exact eight inputs. A failed prediction spends
   its attempt. Endpoints share the original time and memory checks.

## Receipts and limits

Each packet records a TRAIN observation, a wait and the true label arrival at
+2, +4 or +6 logical ticks. The four compact labels encode one 4,096-row batch
of 1,024 copies. A first `serving_active` denial permits one later poll at
arrival +4. A second denial or any other refusal terminates the arm. The
counter at the learner boundary records attempted and returned calls and
rows separately. A successful prefix requires agreement among identities,
logical clocks, controller progress, gate, receipts, update budget and observer.

The ceiling per arm is 1,536 decisions, 512 updates, 2,097,152 TRAIN rows and
48 MiB of logical inputs and targets. This payload figure excludes copies and
other memory costs. Bound observation growth at packet zero, every eighth
update and after the join. Guard reports retain the full sorted prefix of
TRAIN IDs and the decision evidence. Each of 64 guards costs four two-row
calls. Discard every earlier accepted ticket. A final refusal keeps the
original actor and independently retains the candidate. Only packet 512 can
commit, starting before +311 s and returning by +311 s. Verify generation 1
and the candidate digest, roll back the same receipt at +314 s, then verify
generation 2 and the original digest. A refusal retains generation 0.
Both paths keep the +320 s tail.

The [controls](../tests/test_long_feedback_writer.py) use literal states,
invented evidence, isolated packet calls, scripted admission reasons and an
integer clock. Their one-packet accounting example uses local receipt totals
and a synthetic completion marker. They cover uncertain work, altered
receipts, deadlines, rollback, compact labels and release of the shadow
runtime. Sustained service, contention, capacity, latency, utility and
adverse recovery require independent paired evidence.
