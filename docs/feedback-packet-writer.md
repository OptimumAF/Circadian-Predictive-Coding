# One delayed TRAIN packet through the existing inbox

[Issue #977](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/977)
adds [PacketWriter](../scripts/feedback_packet_writer.py) as an opt-in
composition for the first [scheduled identity](long-feedback-schedule.md).
The [recorded pair](long-feedback-measurement.md) keeps its original protocol.
There is no runner, default clock, CLI or new execution grant here.

For all three initial delays under one deadline, use the
[three-packet cycle](feedback-packet-cycle.md). It shares one budget and
inbox across the three scheduled identities.

## Binding and chronology

A trusted owner supplies a fresh [one-update session](../src/app/toy_execution_budget.py),
the original [serving gate](../src/app/resource_sharing.py) with limits
`(1, 1, 1)`, an absolute monotonic origin and exclusive deadline in
nanoseconds, `now_ns`, `wait_until`, `cancelled` and a synchronous TRAIN port.
The wait must honor cancellation and the watchdog, even on an early OS wake,
and report its actual return on the same clock. Clock readings cannot move
backwards. The guard is cooperative. It cannot interrupt an already running
callback. Keep all of these bindings exclusive to this writer for TRAIN.
The same gate may have a serving request active.
As in the [learner step](../src/app/learner_step.py), width and replay caps
are unsupported here. Attach the sampler before construction when limiting
RSS. The constructor rejects incompatible budgets before any scheduled wait.

Call `writer.run(observe, arrive)` once. The source and arrival are separate
trusted callbacks. Both must use the exact existing event records. The writer
checks metadata before accessing each payload, then registers the compressed
events with its private, capacity-one [ExperienceInbox](../src/app/experience_inbox.py).
It does not expose a second drain port.

| Boundary | Required identity or operation |
| --- | --- |
| Observe | Episode `pilot`, sample `packet-1`, model `pilot-base`, tick 0 |
| Consent | Exact TRAIN role with training alone permitted, no candidates, action or reward |
| Arrive | Event `label-1`, same source key, model and TRAIN role, tick 2 |
| Apply | Learner `pilot-new`, update 1 at tick 2 or the single deferred tick 6 |

The observation callback first becomes eligible at origin +80 ms. The
[release floor](feedback-release-floor.md) starts its 50 ms delay after the
observation has returned and the inbox owns its four feature rows. Only
then can the label callback supply its own four binary targets. The writer
never derives labels from the feature matrix or reads a future label to
construct the observation. The real logical clock remains at ticks 0, 2
and optionally 6, independently of physical lateness.

The initial observation consumes one decision, including a refused consent
check. The first eligible poll spends a second decision. The original gate
controls admission inside `ExperienceInbox.drain(max_updates=1)`. Only
a first `serving_active` denial with zero applied and restored work may
spend a third decision. Wait at least 100 ms after that poll returns before
the later poll. Both physical gaps also respect the original absolute due
times. Any other denial or second refusal stops this identity.

## Read work even when the call raises

The owner consumes its entry before waiting or requesting a payload.
`writer.work.terminal` means entry has been spent, including while the call
is active. Replay and nested calls fail before another decision. After
return or failure, read `writer.work` to reconcile the boundaries.

- `decisions`, `deferrals` and `admitted` distinguish a spent choice, a
  real gate denial and an admitted update. A denial consumes no restoration.
- The [restoration meter](feedback-train-blocks.md) debits the packet before
  either copy. Production geometry is 4,096 dense rows and 98,304 logical
  bytes. Its port can still stop at the final cancellation check.
  `sink_attempted` and `sink_returned` count entry into and return from the
  actual supplied TRAIN callback.
- `completed` and `applied` come from the budget and inbox. A raising sink
  leaves the debit and attempted entry visible. A late stop after the inbox
  commits preserves the receipt. Neither outcome admits another attempt.

The inbox owns one literal pair, 96 logical payload bytes. The caller still
owns access, consent provenance, sink lifetime, real controller quotas,
actor binding, memory and watchdog enforcement. The fixed source version
is a trusted fixture declaration. Constructing another writer confers no
permission to reuse the identity or renew the envelope.

The [proposed controls](../tests/test_feedback_packet_writer.py) constrain
the copy seam to two repeats and use inert diagnostics. They cover 12
independent single-packet lanes with up to 24 scripted waits, 20 decisions,
eight gate polls and three paid tiny restorations. No serving timeline,
live training, measured recovery or bounded long-run growth follows from
this software boundary.
