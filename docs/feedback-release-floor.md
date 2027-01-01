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
