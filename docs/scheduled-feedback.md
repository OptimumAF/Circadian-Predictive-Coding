# Short scheduled feedback pilot

The [pair harness](../scripts/run_scheduled_feedback.py) and
[window implementation](../scripts/scheduled_feedback_window.py) connect
the [fixed-arrival reader](scheduled-serving.md) to one paced writer,
the existing shared gate, a shadow learner and guarded publication.
This is a short engineering pilot. No pilot measurement is included.
Long-duration growth, generalization, and deployment acceptance remain open
on [R7.7](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/26).

The [earlier mixed stream](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/726)
had zero measured native intersections. The
[refusal-pressure study](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/743)
admitted its wake after pressure. Neither result predicts how many service
intervals will intersect the writer in this pilot.

## Arrival and update order

Run clean first, adverse second. Both begin with fresh seed-855 NumPy BP
2×4×1 learners, zero biases, signed hidden pairs on each axis, output
weights (0.125, −0.125, 0, 0) and learning rate 0.15. Check the two initial
digests. This fixed order allows cache, allocation and host-load effects.
Each arm keeps one actor, one private candidate, one gate, a single finite
action envelope and one update budget.

- Choose the reader origin 100 ms after setup and the initial fingerprint.
  Issue 3,000 four-row requests 20 ms apart, last due at 59.98 s. Each read
  uses both signs on each axis at magnitude 0.59. Check its returned actor
  version and exact prediction against a detached fingerprint. Count
  response times above 40 ms as misses. No request waits for a native signal.
- Writer tick zero is 80 ms after that origin. One tick is 25 ms.
  Packet i, numbered from 1, arrives for observation at tick 16(i−1).
  Record it, then spend a wait decision before its labels arrive. Record
  labels after 2, 4 or 6 ticks cyclically. Use the physical due time and
  the declared logical tick. Keep actual operation intervals when delayed.
- Each of 128 packets contains four axis rows at magnitude 0.82, ordered
  old negative, old positive, new negative, new positive. Positive means
  target 1. In the adverse arm invert both new labels on packets 17–48
  inclusive and the old negative label on every multiple of 11 outside
  that interval. This gives 64 new and 8 old inversions.
- The periodic reference (period 2) requests one update at label arrival.
  Only a normal `serving_active` deferral allows one later opportunity
  four ticks (100 ms) after the original due time. Retain both decisions.
  A second deferral, failed call, wrong receipt or missing update ends the
  pair. No forced gate collision, replay, reset or extra training follows.

## Publication and recovery

Every eighth completed packet tests two inner guard examples per task at
magnitude 0.73. The [existing policy](../src/adapters/native_wake_publication.py)
requires new utility at least 0.5, nonnegative gain, no old drop, numerical
and action safety, at most 60 ms candidate prediction time and at most
65,536 serialized candidate bytes. Keep every refusal. Discard every early
accepted ticket. Report the first later guard pass after the first refusal,
or no observed recovery. That pass alone establishes neither durable
recovery nor deployment.

Only the last accepted guard **at packet 128** can publish. Save a separate
private candidate snapshot, fingerprint its predictions and commit using
the original ticket. Record the actual commit interval. At +55 s invoke
the [one-step rollback](../src/app/serving_promotion.py) on that exact
publication and record its interval. Verify generation 1, then generation 2
and the original state digest. Require verified requests wholly before,
during and after deployment. Transition-straddling requests stay in the
service population but cannot establish stable service on either side.
A rejected final guard leaves the original actor in service. It receives
no publication or rollback credit.

After **both** windows finish and both readers join, evaluate four detached
states per arm, in order. `initial` is the original actor, `candidate` is
the final private learner, `deployed` is the actual actor after the final
decision, and `final` is the restored or unchanged actor. Each read contains
eight independent endpoint rows, both signs per axis at 0.64 then 0.68.
Report probabilities, correct counts, accuracy and 1 minus mean squared
probability error separately for old and new. Reconcile served and private
snapshots according to publication status. All sets share the same axis
geometry. No endpoint is available to the chooser or guards.

## Work and time budgets

| Per arm | Maximum calls | Rows per call | Maximum rows |
|---|---:|---:|---:|
| Shared live prediction | 3,000 | 4 | 12,000 |
| Guard (actor and candidate, new and old) | 64 | 2 | 128 |
| Service fingerprint | 2 | 4 | 8 |
| Detached endpoints | 4 | 8 | 32 |
| All predictions | 3,070 | | 12,168 |
| Separate native TRAIN | 128 | 4 | 512 |

Across both arms allow at most 768 decisions, 256 native updates,
1,024 TRAIN rows, 32 guards, two commits, two rollbacks and 6,140
prediction calls covering 24,336 rows. A rejected final guard needs only
the initial fingerprint. The guard builder distinguishes two-row evaluation
calls from four-row live prediction calls. Forking and restoring models
are included in phase time, outside prediction counts.

Absolute monotonic timestamps give actual request, native, decision, guard,
commit, rollback and endpoint intervals. `active_writer_ns` sums timed
writer phases excluding endpoint readouts. `endpoint_ns` measures detached
evaluation phases. `service_ns` sums available service spans. These
intervals can overlap, and writer phases include native work. Never sum
them to obtain elapsed wall time. The arm wall covers setup through join
and reconciliation, before endpoint scoring. Pair wall also covers both
sets of endpoints and report preparation. The last report encoding and
write have external process cost. Use request due, start and end to
distinguish delay, service and response tails. Overlap needs a positive
intersection of timed service and native execution. An empty overlap
population has unavailable quantiles.

The process RSS sampler runs every 5 ms. Retain absolute bytes at setup,
each guard and after joining, with applied-update, decision and native
counts. Report each phase and the whole-process high water. Previous arm
retention and growing telemetry contribute to RSS. Sampling can miss peaks.

## Limits and failures

- The reader stop at +64 s is cooperative. After checking the actor the
  writer waits to +61 s. Join through +66 s at most, capped by the pair
  deadline. On writer failure cancel the reader and allow at most two
  seconds within those limits. Reader failure wakes the waiting writer.
  A live worker means unresolved costs. Its call counts remain unknown.
- One 150 s cooperative wall budget and 256 MiB absolute sampled RSS cover
  the pair. In-flight calls can overrun. Before any real execution, freeze a
  separate prospective issue with integrated source and dependency pins,
  exact CPU host and command, D: output and retention, DevGuard admission
  and an external process watchdog covering imports, blocking callbacks,
  joins and final I/O. Require OMP, MKL and OpenBLAS thread variables set
  to one before Python starts. The program checks settings only.
- The module accepts `--describe` or `--output` with a fresh exclusive
  destination. One UTF-8 JSON receipt may use at most 4 MiB. Operational
  failure suppresses paired scores and latency summaries. Retain attempts,
  returned work and refusal evidence. A compact incomplete receipt can omit
  malformed or excessive detail. Preserve any missing or partial output
  as a failed attempt. No reruns.

For software checks only, use
`python -B -m pytest -p no:cacheprovider tests/test_scheduled_feedback.py`.
The [tests](../tests/test_scheduled_feedback.py) use an invented learner
and clock with two packets and five reads per arm. They do not construct a
BP learner or run the scheduled pilot.
