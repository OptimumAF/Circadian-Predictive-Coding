# Guard every eighth delayed update

[GuardedCycle](../scripts/feedback_packet_cycle.py) runs the writer side of
[one scheduled arm](long-feedback-schedule.md). Use the
[three-packet cycle](feedback-packet-cycle.md) for the shorter prefix.
The full cycle has 512 packets and 64 guard decisions.

## Bind one owner

```python
from scripts.feedback_packet_cycle import GuardedCycle

cycle = GuardedCycle(
    origin_ns=origin_ns, deadline_ns=deadline_ns, now_ns=now_ns,
    wait_until=wait_until, cancelled=cancelled, gate=gate,
    budget=budget, train=train, guard=guard,
)
receipts = cycle.run(observe, arrive)
```

Supply a fresh gate with `SharingLimits(1, 512, 1)` and an unused
`ToyBudgetSession` with `max_training_updates=512`. Only this writer may
train through them. Serving may share the gate. Follow the
[width, replay and RSS limits](feedback-packet-writer.md#binding-and-chronology).
Use one monotonic nanosecond clock. Set the exclusive deadline after the
origin and at most 311 seconds from it. Each callback spends time against
that same deadline. Before each observation and poll and on both sides
of each guard, the cycle reconciles TRAIN admissions, deferrals, updates
and replay charges against the work it owns. A mismatch stops the writer.
These checks cannot prevent concurrent use by an untrusted caller.

## Follow one packet through the guard

Supply the [packet identities and four-row inputs](feedback-packet-cycle.md#bind-once)
for each one-based number through 512. Read the ticks from
[`SCHEDULE.packets[number - 1]`](../scripts/long_feedback_schedule.py).
The caller supplies clean or adverse targets at arrival. In the adverse
arm, invert both new labels in the four `flip_new` bursts. Elsewhere
`flip_old` inverts the old negative alone. Packet 22 lies in a burst, so
its multiple of eleven adds no extra inversion. The writer checks the
envelope and row shape. The caller owns label correctness.

Observation targets stay 600 ms apart on the original clock. Start the
50, 100 or 150 ms [label delay](feedback-release-floor.md) after the inbox
records the observation. A first unpaid `serving_active` refusal permits
one later poll at least 100 ms after the first poll returns. All other
refusals stop the cycle.

For example, packet 8 is due at +4,280 ms. An observation recorded at
+4,300 ms pushes its label to at least +4,400 ms. A qualifying refusal
returning at +4,410 ms puts the next poll at +4,510 ms or later. After a
successful poll the writer reconciles the receipt and all paid work, then
checks time, cancellation and ownership before calling `guard(8)`.
It checks them again before crediting the verdict. Packet 9 stays due at
+4,880 ms even if the guard runs late. For detached comparisons at these
boundaries, bind the [assessment callback](feedback-assessment.md) directly.

## Read the two receipts

On success `run` returns 512 ordered updates. On either exit inspect
`cycle.work` for packet timings, admissions,
[restoration charges](feedback-train-blocks.md#charges-and-copies),
sink attempts, returns and commits. Up to 1,536 decisions cover observations
and polls. The 64 guard callbacks have a separate
[record](../scripts/feedback_guard_meter.py) in `cycle.guards`.

| Guard stops at packet 8 | `attempted` | `returned` | `verdicts` | `checked_ns` |
| --- | ---: | ---: | --- | --- |
| Raises | 1 | 0 | `()` | `()` |
| Returns integer 1 | 1 | 1 | `()` | `()` |
| Returns True at the deadline | 1 | 1 | `(True,)` | `()` |

Each case retains eight commits and `recommendation=None`. A timely exact
boolean, including `False`, lets the cycle continue. Only the checked
verdict at packet 512 sets `recommendation`. Earlier decisions cannot
authorize a release. The first call consumes the cycle. Its `work.terminal`
flag is already true during the call. Nested or repeated entry raises
`RuntimeError`. Never retry after failure, even if a TRAIN return is uncertain.

The caller owns the guard checks, synchronous ports, cancellation,
watchdog and memory enforcement. Deadlines cannot interrupt a running call.
The cycle offers no publication, snapshot or rollback. The
[recorded pair](long-feedback-measurement.md) stays spent. This interface
supplies no measurement or permission to run a study.
