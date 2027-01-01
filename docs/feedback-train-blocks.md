# Keep the four original rows until a paid TRAIN call

The [long feedback pair](long-feedback-measurement.md) retained 48 MiB of
logical TRAIN arrays per arm. Each packet repeated four rows 1,024 times.
The [optional helper](../scripts/feedback_train_blocks.py) stores the four
rows once per packet and restores that same order inside a future paid
update. [Issue #972](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/972)
covers the software seam. The recorded pair and its writer keep their
original behavior.

## Where a future writer could use it

1. At observation, give `ObservedRows` the four original two-column
   features. Carry that value only as the opaque feature field of the
   original training experience. No future label or schedule inversion
   belongs in the observation.
2. At actual label arrival, give `ArrivedRows` four binary one-column targets
   in the same order. Keep that value in the original label event. Preserve
   both roles, permissions, packet and event IDs, version and times. The
   [inbox](../src/app/experience_inbox.py) still owns matching and eligibility.
   Both constructors copy finite native float64 rows into independent immutable
   bytes in C order. No run-wide template lookup or reuse is assumed.
3. Bind one `RestorationMeter(max_packets)` to the serial writer's lifetime
   allowance, including forks. Inside the existing admitted
   [update](../src/app/learner_step.py), a future learner adapter can call
   `meter.train_batch(observed, arrived, timed_learner.train_batch)`.
   The trusted synchronous port sees only the two restored arrays. Supply the
   original bound port from the writer. Never accept a callable from a packet
   or a controller. Predictions, guards and evaluation use their original paths.

The meter grants no consent, arrival proof, matching authority, replay or
additional native work. The original owner must enforce those checks and
retain its own cumulative budget, diagnostic, admission and failure records.
One meter accounts for one arm. Setting an allowance on a new object cannot
renew the caller's budget.

## Charges and copies

The public method always uses the [scheduled repeat count](long-feedback-schedule.md).
It charges one packet, 4,096 rows and 98,304 logical bytes before decoding or
allocating either output. Each fresh writable C-contiguous array owns its
storage. Reshaping the destination for assignment repeats all four rows in
order, including the sign of zero. The callback sees the same dense shapes
as before, 4,096 × 2 features and 4,096 × 1 targets. Restore outside the
native-only timer and include it in total writer time.

| Logical payload | One packet | 512 complete packets |
| --- | ---: | ---: |
| Stored observation and arrived targets | 64 + 32 bytes | 48 KiB |
| Charged dense inputs | 98,304 bytes | 48 MiB |
| Charged TRAIN rows | 4,096 | 2,097,152 |

`meter.work` is a detached accounting snapshot. A busy, exhausted or wrongly
typed submission cannot start expansion. A paid copy failure leaves the
full reservation in place with zero additional callback attempts. An
exception during the callback also retains its attempt. A physical return
counts before diagnostic validation. Any failure after reservation stops
that meter. Preserve the partial ledger. Never retry an uncertain update.

The meter stores counters only. A callback or exception traceback can still
retain the transient arrays. The table excludes object overhead, copies,
inbox identities, receipts, telemetry, native state and workspace. The
512-identity quota still fills. These figures establish no steady-state RSS,
indefinite learning or actor availability.

The [twelve proposed controls](../tests/test_feedback_train_blocks.py) use
literal four-row inputs and two copies in the private kernel. The public
4,096-row geometry is accounted for by arithmetic only. The controls allow
nine entries including refusals, five debits for at most 40 logical rows
and 960 bytes, nine expansion attempts including one failed allocation,
and four inert sink entries. Integration and any measurements need a separate
prospective decision.
