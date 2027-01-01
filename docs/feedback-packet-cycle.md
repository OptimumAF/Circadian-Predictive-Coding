# Three delayed TRAIN packets on one clock

Use [PacketCycle](../scripts/feedback_packet_cycle.py) when the first three
[scheduled packets](long-feedback-schedule.md) must share a deadline and
work allowance. The [single-packet writer](feedback-packet-writer.md)
still handles packet one alone.
For all 512 packets and a guard after every eighth update, see the
[guarded cycle](guarded-feedback-cycle.md).

## Bind once

```python
from scripts.feedback_packet_cycle import PacketCycle

cycle = PacketCycle(
    origin_ns=origin_ns, deadline_ns=deadline_ns, now_ns=now_ns,
    wait_until=wait_until, cancelled=cancelled,
    gate=gate, budget=budget, train=train,
)
receipts = cycle.run(observe, arrive)
```

Supply a fresh serving gate with `SharingLimits(1, 3, 1)` and a fresh
[budget session](../src/app/toy_execution_budget.py) with
`max_training_updates=3`. Only this writer may use them for TRAIN.
Use the [original budget rules](feedback-packet-writer.md#binding-and-chronology)
for width, replay and RSS. One inbox, logical clock and restoration meter
cover all three updates.
Success returns three ordered `AppliedExperience` receipts for `pilot-new`.

Each callback takes the one-based packet number `n`. Supply an `Experience`
from `observe(n)` and a separate `LabelArrival` from `arrive(n)`. Use episode
`pilot`, sample `packet-{n}`, event `label-{n}` and source `pilot-base` in
order. Use role `train` with only training permitted. Omit candidates,
actions and rewards. Supply four finite float64 feature rows of width two,
then four binary float64 targets of width one at arrival.

| Packet | Observation tick | Label tick | Optional later tick | Earliest observation | Minimum label gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 2 | 6 | +80 ms | 50 ms |
| 2 | 24 | 28 | 32 | +680 ms | 100 ms |
| 3 | 48 | 54 | 58 | +1,280 ms | 150 ms |

Use one monotonic nanosecond clock. The wait takes an absolute target and
returns its actual wake time. Every wake must precede the original deadline.
Start each [label gap](feedback-release-floor.md) after the observation
returns and the inbox owns the rows. A second observation that finishes at
+696 ms delays its label until at least +796 ms. Packet three stays due at
+1,280 ms. Only a first `serving_active` denial with no paid update permits
one later poll, at least 100 ms after the first poll returns. A second
denial or any other refusal stops the cycle.

## Reconcile partial work

After return or failure, read `cycle.work.timings` in packet order.
Each of the three slots uses the [original timing fields](feedback-release-floor.md#read-the-first-packets-timing-record).
An untouched slot has all fields set to `None`. Each observation and each poll
cost one decision. Each gate denial increments `deferrals`. The cycle allows
up to nine waits, nine decisions, six polls and three admissions.
Three [restoration charges](feedback-train-blocks.md#charges-and-copies)
cover 12,288 repeated rows and 294,912 logical bytes. The three stored
pairs occupy 288 logical bytes before object overhead and copies.

Compare `admitted` and `restoration.charged` with `sink_attempted`,
`sink_returned`, `completed` and `applied`. A raising sink can leave paid
work with an uncertain outcome. A failed clock check after commit can
leave a receipt without a return stamp. `terminal` means entry was spent,
even during the call. Nested or repeated calls raise `RuntimeError`.
Never retry or renew the budget after a failure.

The caller owns the clock, cancellation-aware wait, consent, synchronous
TRAIN port, watchdog and memory limits. Checks cannot interrupt a running
callback. These three packets establish neither sustained service nor
independent samples. The [recorded pair](long-feedback-measurement.md)
remains spent. Any live measurement needs separate admission.
