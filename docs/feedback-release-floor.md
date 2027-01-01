# Preserve physical feedback gaps after a late observation

[Issue #957](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/957)
adds an [opt-in timing helper](../scripts/feedback_release_floor.py) for a
future writer. The [recorded pair](long-feedback-measurement.md) used
absolute [opportunities](long-feedback-pair.md). After a late observation,
a label can arrive on schedule while the gap shrinks. The new gate keeps both
constraints. It has no connection to the spent pair.

## One packet, one owner

Use the [original schedule](long-feedback-schedule.md) and one monotonic
integer nanosecond clock. Create one `PacketRelease` per one-based packet
with the common origin, an exclusive absolute deadline and an injected
`wait_until(target_ns)`. The callback must check cancellation and deadlines,
wait against the absolute target, then return the actual clock reading.
Propagate interruption. The caller still checks the watchdog immediately
before acting and records the actual phase boundaries.

1. Save the observation return before any intervening decision. Call
   `label(observation_return_ns)` before entering the label phase. The
   earliest wake is the later of the original label due time and observation
   return plus the packet's 50, 100 or 150 ms gap.
2. After reconciling the first paid poll, pass its actual return stamp and
   reason to `after_first_poll`. A successful poll returns `None`. Only
   `serving_active` can yield a later wake. Its floor is the later of the
   original deferred due time and denial return plus 100 ms.
3. Keep the original logical ticks, subsequent due times and accounting.
   Every poll spends a decision. The caller owns packet and receipt identity
   and must stop on a second denial or any failed or uncertain operation.
   A failed wait spends that opportunity. A wake one nanosecond early or
   exactly at the deadline fails.

For example, with a 1,000 ms origin, packet two is due at 1,680 ms and its
label at 1,780 ms. If observation returns at 1,696 ms, label entry must wait
until at least 1,796 ms. A first refusal returned at 1,811 ms moves the
conditional floor to 1,911 ms. Packet three is still due at 2,280 ms.

The [prospective controls](../tests/test_feedback_release_floor.py) specify
12 independent gates and at most 10 scripted callback entries in total,
including failures. They use integer literals without a runtime or real
clock. Any future integration needs its own source freeze, ledger of due
and realized times, admission and work limits.

## Read the first packet's timing record

After [the writer](feedback-packet-writer.md) returns or raises, read
[`writer.work.timing`](../scripts/feedback_packet_writer.py). This frozen
`PacketTiming` record reuses the writer's existing clock checks. All stamps
are absolute integer nanoseconds on the caller's clock.

| Fields | What the writer checked |
| --- | --- |
| `observation_wake_ns`, `label_wake_ns`, `deferred_wake_ns` | The clock after a wait passed its target check, before entering the next phase. |
| `observation_return_ns` | The clock after the inbox took ownership of the observation. |
| `first_poll_return_ns`, `second_poll_return_ns` | The clock after the corresponding poll reconciled its work, before the next decision or final receipt check. |
| `first_deferred_reason`, `second_deferred_reason` | The gate's reason at each refusal, even if the next clock check fails. |

For this first packet, `label_wake_ns` must be at least 50 ms after
`observation_return_ns`. A deferred wake must be at least 100 ms after
`first_poll_return_ns`. Compare only present stamps. These differences
are lower bounds on the gaps from observation return to label entry and
from first poll return to the second poll. The clock check can occur after
the wait callback returns. Neither difference measures an individual
callback or establishes the exact instant a label became available.

`None` marks an unavailable stamp or no recorded refusal. A failed check
can leave a missing return time even after the inbox committed an update.
A successful first poll also leaves the second poll fields empty. Only
`serving_active` permits the deferred wait. A missing reason alone cannot
prove success. Reconcile the charges and completions using the
[work counters and receipts](feedback-packet-writer.md#read-work-even-when-the-call-raises).
Partial timing never grants a retry.
