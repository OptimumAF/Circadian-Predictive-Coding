# Short scheduled feedback pilot

The [pair harness](../scripts/run_scheduled_feedback.py) and
[window implementation](../scripts/scheduled_feedback_window.py) connect
the [fixed-arrival reader](scheduled-serving.md) to one paced writer,
the existing shared gate, a shadow learner and guarded publication.
In the single [frozen pair for #873](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/873#issuecomment-8277175828),
each arm kept its original actor through all 128 private updates. The final
candidate then served **202 clean and 201 adverse requests** between commit and
rollback. Both arms verified the return to the original state. All 6,000
requests met the 40 ms response budget. None intersected a native update.

The [earlier mixed stream](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/726)
also recorded zero native intersections. The
[refusal-pressure study](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/743)
admitted its wake after pressure. Here the writer encountered no gate
deferrals. [R7.7](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/26)
remains open for sustained contention, long-duration memory behavior and
broader utility.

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

## Service, recovery and costs (#873)

The [prospective freeze](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/873#issuecomment-8277175828) fixed
[the source and schedule](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/104e722094d61725ce22309efe6115e291ef7ef9/docs/scheduled-feedback.md)
before the one admitted clean → adverse pair. The local receipt is
`complete`. The watchdog recorded exit 0, zero active processes
at cleanup and 1,729,307 bytes of JSON. The pinned read-only
auditor passed with the observed exit code and SHA-256. A separate read-only
review recomputed the intervals, the update and guard sequence and the
endpoint scores from the saved JSON. Neither check repeated the trial.

### Which actor answered

Use actual start and return timestamps for each verified service call.
The new version had to start strictly after commit completed and finish
strictly before rollback began. Strict inequalities and the harness's
inclusive boundary rule give identical counts here. No service call crossed
either transition. The times below are seconds from each arm's own origin.
The last column sums time inside individual calls, excluding the gaps.

| Arm | Stable version | Zero-based indices | Calls | First start to last return (s) | Service (ms) |
|---|---|---|---:|---:|---:|
| Clean | Base before | 0–2548 | 2,549 | 0.0102425–50.9689333 | 253.2013 |
| Clean | Published | 2549–2750 | 202 | 50.9929020–55.0122379 | 19.0039 |
| Clean | Base restored | 2751–2999 | 249 | 55.0276378–59.9838809 | 25.1694 |
| Adverse | Base before | 0–2549 | 2,550 | 0.0103914–50.9882245 | 249.9019 |
| Adverse | Published | 2550–2750 | 201 | 51.0019313–55.0038921 | 19.4857 |
| Adverse | Base restored | 2751–2999 | 249 | 55.0349325–59.9912357 | 26.4127 |

Both publications changed `pilot-base` to `pilot-new` at generation 1.
Rollback of that exact publication returned generation 2 and restored the
original digest. Each of the 6,000 reads returned a version and passed the
harness's exact fingerprint check. The receipt retains the verification
flags and versions. It omits the individual live probability vectors.

| Boundary, seconds from origin | Clean | Adverse |
|---|---:|---:|
| Native update 128 returned | 50.9887929 | 50.9905613 |
| Commit began | 50.9920605 | 50.9933384 |
| Commit returned | 50.9927543 | 50.9939849 |
| Rollback began | 55.0123285 | 55.0039750 |
| Rollback returned | 55.0123489 | 55.0039903 |
| Interior available for stable new service (s) | 4.0195742 | 4.0099901 |
| First new reply returned | 50.9929538 | 51.0020353 |
| First restored reply returned | 55.0277584 | 55.0350564 |

In both arms 201 requests were **due** strictly inside the stable deployment
interval. In clean, request 2549 was due at 50.9800000 s, queued across commit
and started 0.1477 ms after commit returned. It used the new actor. All 201
adverse new-version calls were also due in that interval. Charge every read
against its original deadline.

| Visibility lag (ms) | Clean | Adverse |
|---|---:|---:|
| Last native return to commit return | 3.9614 | 3.4236 |
| Last native return to first new reply | 4.1609 | 11.4740 |
| Commit return to first new service start | 0.1477 | 7.9464 |
| Commit return to first new reply | 0.1995 | 8.0504 |
| Last new reply to rollback start | 0.0906 | 0.0829 |
| Rollback return to first restored start | 15.2889 | 30.9422 |
| Rollback return to first restored reply | 15.4095 | 31.0661 |

The learner applied updates 1–128 in order in each arm. Every training
receipt named the original actor and the private learner. All 16 guards in each arm
attested distinct candidate digests and revisions `[8,0,0]` through
`[128,0,0]` in increments of eight. Each guard's training IDs covered its
packet prefix. Between the end of update 1 and the start of update 128,
2,542 clean and 2,543 adverse requests completed wholly on the original actor.
Only revision 128 became public. The first update completed 50.8576355 s in clean
and 50.8588669 s in adverse before commit returned. The original actor served
no additional call between the last native return and commit.
Rollback therefore verifies service and state restoration after publication.
There were no later native updates against the published version.

### Guard refusals and recovery

Each arm charged 128 observations, 128 waits, 128 delayed four-label arrivals
and 128 one-update admissions. The repeating label delays of 50, 100 and
150 ms had 43, 43 and 42 packets respectively. Neither arm spent a second
opportunity or left work outstanding.
The writer requested no replay or sleep actions.
All 16 clean guards passed. The runner discarded 15 tickets and published
the last. In the adverse arm, 64 new and eight old labels were inverted.
Twelve guards passed, 11 tickets were discarded and the last was committed.

The original guard utilities were 0.787352702084 old and 0.75 new. Adverse
packets 8, 16 and 24 passed. These are the four refusals, the first later
pass and the final decision. Utilities here use guard rows only.

| Packet | Old utility | New utility | Decision |
|---:|---:|---:|---|
| 32 | 0.923541676556 | 0.683333939666 | Reject on gain |
| 40 | 0.944691969174 | 0.569950379706 | Reject on gain |
| 48 | 0.961171545243 | 0.460270670340 | Reject on utility floor and gain |
| 56 | 0.959877322368 | 0.689349806069 | Reject on gain |
| 64 | 0.968520360122 | 0.832226572252 | Pass, discard |
| 128 | 0.993552774922 | 0.993951934180 | Pass, commit |

The first pass after refusal came at packet 64, 12.7536897 s and 32 updates
after the first refusal, 6.3007714 s and 16 updates after the low at
packet 48, and 3.1433286 s and eight updates after the last refusal.
These differences use guard completion times. All nine guards from 64
through 128 passed. Commit completed 25.6531102 s after the recovery
check. Packet 64's discarded candidate never served a request. The first
new response returned 25.6611606 s after that pass. Each serialized
candidate occupied 689 bytes. Maximum candidate prediction time was
0.0184 ms clean and 0.0156 ms adverse.

### Detached endpoint probabilities and utility

The first endpoint call started 0.6599 ms after the second arm ended.
Each arm scored initial, candidate, deployed and final in that order.
The four probabilities per cell follow −0.64, +0.64, −0.68, +0.68 on the named
axis. Labels are 0, 1, 0, 1, with a tie at 0.5 classified as positive. The
table rounds probabilities to nine decimals and utility to twelve. The
read-only check used the stored probabilities before rounding.

| Arm | Snapshot | Task | Positive probabilities in row order | Correct | Accuracy | Utility |
|---|---|---|---|---:|---:|---:|
| Clean | Initial | old | 0.464752341 / 0.535247659 / 0.463097264 / 0.536902736 | 4/4 | 1.00 | 0.784773092700 |
| Clean | Initial | new | 0.500000000 / 0.500000000 / 0.500000000 / 0.500000000 | 2/4 | 0.50 | 0.750000000000 |
| Clean | Candidate | old | 0.052249373 / 0.947750627 / 0.046298925 / 0.953701075 | 4/4 | 1.00 | 0.997563206263 |
| Clean | Candidate | new | 0.051134375 / 0.948865625 / 0.045052419 / 0.954947581 | 4/4 | 1.00 | 0.997677777601 |
| Clean | Deployed | old | 0.052249373 / 0.947750627 / 0.046298925 / 0.953701075 | 4/4 | 1.00 | 0.997563206263 |
| Clean | Deployed | new | 0.051134375 / 0.948865625 / 0.045052419 / 0.954947581 | 4/4 | 1.00 | 0.997677777601 |
| Clean | Final | old | 0.464752341 / 0.535247659 / 0.463097264 / 0.536902736 | 4/4 | 1.00 | 0.784773092700 |
| Clean | Final | new | 0.500000000 / 0.500000000 / 0.500000000 / 0.500000000 | 2/4 | 0.50 | 0.750000000000 |
| Adverse | Initial | old | 0.464752341 / 0.535247659 / 0.463097264 / 0.536902736 | 4/4 | 1.00 | 0.784773092700 |
| Adverse | Initial | new | 0.500000000 / 0.500000000 / 0.500000000 / 0.500000000 | 2/4 | 0.50 | 0.750000000000 |
| Adverse | Candidate | old | 0.112770836 / 0.925354234 / 0.104086781 / 0.931255210 | 4/4 | 1.00 | 0.991537710983 |
| Adverse | Candidate | new | 0.112944594 / 0.921317495 / 0.101968646 / 0.928814484 | 4/4 | 1.00 | 0.991396899858 |
| Adverse | Deployed | old | 0.112770836 / 0.925354234 / 0.104086781 / 0.931255210 | 4/4 | 1.00 | 0.991537710983 |
| Adverse | Deployed | new | 0.112944594 / 0.921317495 / 0.101968646 / 0.928814484 | 4/4 | 1.00 | 0.991396899858 |
| Adverse | Final | old | 0.464752341 / 0.535247659 / 0.463097264 / 0.536902736 | 4/4 | 1.00 | 0.784773092700 |
| Adverse | Final | new | 0.500000000 / 0.500000000 / 0.500000000 / 0.500000000 | 2/4 | 0.50 | 0.750000000000 |

The candidate and deployed vectors agreed exactly in both arms. The
initial and final vectors also agreed exactly. Restoring the actor removed
the new task's two additional correct predictions. Both deployed actors
scored 4/4 on each task. Adverse deployed utility was lower than clean by
0.006025495280 on old and 0.006280877744 on new. These endpoints reuse the
same axis geometry as the stream and guards. They cannot establish transfer
to other tasks or isolate the effect of label inversions from run order.

The saved state digests agreed for every indicated pair. In each arm only the
last guard's candidate digest matched the published snapshot.

| Arm | Matching state identities | Digest |
|---|---|---|
| Both | Initial = final | `35cf288cf9fc9c470fc74f910cdfb56d3582766ef0cf10f1de2e4b56507d33db` |
| Clean | Candidate = deployed | `36b2870abbe37949d0218dc1cb3431be245966da9ecb5858526bfb9b3acf20db` |
| Adverse | Candidate = deployed | `a259b391cde4011c32d0cf223b5bad90fc8892e2276cf0217b5219dde4b210db` |

### Response, service and overlap

All 3,000 scheduled requests in each arm returned in order and passed
verification. The nearest-rank quantiles below include every slot. Delay is
start minus due, service is end minus start, response is end minus due.
Both arms had zero responses above 40 ms. One adverse request exceeded
the 20 ms arrival spacing. It still met the response budget.

| Arm and interval (ms) | p50 | p95 | p99 | Maximum |
|---|---:|---:|---:|---:|
| Clean delay | 8.1999 | 15.0963 | 15.7069 | 18.2283 |
| Clean service | 0.0959 | 0.1423 | 0.1854 | 0.4869 |
| Clean response | 8.2915 | 15.2148 | 15.8083 | 18.3209 |
| Adverse delay | 8.1656 | 15.1218 | 15.8521 | 22.3832 |
| Adverse service | 0.0958 | 0.1424 | 0.1872 | 0.7919 |
| Adverse response | 8.2715 | 15.2488 | 15.9482 | 22.4776 |

Grouping by stable version shows the response tails in each service window.
All six groups use the original due time.

| Stable window response (ms) | p50 | p95 | p99 | Maximum |
|---|---:|---:|---:|---:|
| Clean before | 8.3077 | 15.2323 | 15.8098 | 18.3209 |
| Clean published | 7.9805 | 14.8088 | 15.8503 | 16.1126 |
| Clean restored | 8.4756 | 15.1915 | 15.7725 | 15.8762 |
| Adverse before | 8.2827 | 15.2721 | 15.9482 | 22.4776 |
| Adverse published | 8.1720 | 14.9894 | 15.9541 | 16.2929 |
| Adverse restored | 8.1954 | 14.9951 | 15.7008 | 16.2642 |

Each arm recorded 128 positive-duration native calls. No request's actual
service interval had positive intersection with any of those calls.
Overlap-conditioned service quantiles are unavailable. The wider controller
decision intervals did intersect service. Clean had 15 wait and 24 wake
intersections totaling 3.2239 ms. Adverse had 21 wait and 28 wake intersections
totaling 3.7817 ms. No service interval intersected a guard, commit or rollback.
The absence of native overlap limits what these tails say about contention.

### Cost, elapsed time and memory

Both arms reconciled every attempted call. Each used 256 of 384 decisions,
128 of 128 updates, 512 TRAIN rows, 16 guards, one commit and one rollback.
Each used 3,000 live calls, 64 guard calls, two fingerprints and four endpoint
calls. This reaches 3,070 predictions and 12,168 predicted rows per arm.
Across the pair the runtime charged 512 of 768 decisions, 256 updates on
1,024 TRAIN rows, 32 guards, 26 discards, two commits and two rollbacks.
It made 6,140 predictions on 24,336 rows.
Both readers joined. Neither left a live worker or an active gate lease.

| Timed work | Calls clean / adverse | Clean ms | Adverse ms |
|---|---:|---:|---:|
| Fingerprint | 2 / 2 | 0.4995 | 0.2764 |
| Observe packet | 128 / 128 | 87.4457 | 85.8564 |
| Record labels | 128 / 128 | 83.4172 | 87.8685 |
| Controller decision | 256 / 256 | 273.9900 | 279.0390 |
| Wait inside decisions | 128 / 128 | 46.8850 | 47.6213 |
| Wake inside decisions | 128 / 128 | 227.1050 | 231.4177 |
| Guard | 16 / 16 | 25.6217 | 24.9178 |
| Discard | 15 / 11 | 0.2355 | 0.1528 |
| Commit | 1 / 1 | 0.6938 | 0.6465 |
| Rollback | 1 / 1 | 0.0204 | 0.0153 |
| Active writer total | 547 / 543 | 471.9238 | 478.7727 |
| Native update inside decision | 128 / 128 | 26.4451 | 25.5619 |
| Live service total | 3,000 / 3,000 | 297.3746 | 295.8003 |
| Detached endpoints | 4 / 4 | 0.5815 | 0.4814 |
| Arm wall before endpoints | 1 / 1 | 61135.2855 | 61119.3696 |

Each wake decision includes the native update. Native p50, p95, p99 and
maximum durations were 0.1874 / 0.2742 / 0.3335 / 1.5902 ms clean and
0.1886 / 0.2693 / 0.3455 / 0.4237 ms adverse. The last reader returned
at +59.9839332 s in clean and +59.9912916 s in adverse. Joins returned at
+61.0098277 s and +61.0020460 s, before their respective +66 s limits.

The pair's internal wall was 122.2695149 s. The separate host watchdog
observed 123.0251502 s including startup and publication, followed by
0.0647 ms of cleanup. The 150 s process limit held. Native work sits
inside decisions and service overlaps some decisions. Use the wall clocks directly.

| RSS in bytes | Clean | Adverse |
|---|---:|---:|
| Setup | 40,083,456 | 44,122,112 |
| At guard 128 | 42,496,000 | 45,953,024 |
| After join | 43,655,168 | 46,465,024 |
| Setup to last guard increase | 2,412,544 | 1,830,912 |
| Last guard to post-join increase | 1,159,168 | 512,000 |
| Setup to post-join increase | 3,571,712 | 2,342,912 |

The paired process started at 37,449,728 bytes and peaked at
51,023,872 sampled bytes, an increase of
13,574,144 bytes over 10,516 samples. The high water stayed below
256 MiB. Each arm recorded 18 checkpoints, at setup,
every eighth packet and after joining. RSS rose throughout. These figures include
telemetry retention, and the adverse run shares a process with the retained
clean arm. The final per-arm sample follows the join, before detached scoring.
The process receipt gives the high water and start value, with no separate
final RSS reading. The pilot cannot establish a steady memory bound.

### Receipt custody

The [prospective freeze](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/873#issuecomment-8277175828)
records the interpreter, host, dependencies and admission command.
Source `104e722094d61725ce22309efe6115e291ef7ef9` ran on Windows x64
with Python 3.11.0 and NumPy 2.4.6. The three numerical thread variables
were set to one. The program checks those settings only. The admission
reserved 1 GiB. The host tracked two job processes, with zero active at
cleanup. The 1,729,307-byte JSON stayed below the 4 MiB limit.
The read-only audit used the observed exit code 0 and the measured SHA-256.

The original receipts and verification tools are local to
`D:/Dev/_Temp/circadian-491-resume`. Rechecking individual request times,
training IDs and memory checkpoints requires the retained files.

| Local file | SHA-256 |
|---|---|
| `feedback-873.json` | `67ded239c13036786b8bc240a209599af8451746990eec750d604ba3afb0dd49` |
| `feedback-873-host.json` | `456fa2dd3c4b0d9b78fc2d8a100eeaef04e318a387f9e11ac37fcee49b61fdf6` |
| `watch855.py` | `c46b40db5e19d212ed493d440c6e31825935c0413cd078c7e174e02c893d8330` |
| `audit855.py` | `338c2ef545ae106c930cdd3f6d1b3c66aa691935cdc3139e0a9c1ff1c42f8c7f` |

This pair used the sole authorized attempt. The next question for
[R7.7](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/26)
is whether service tails and memory remain bounded during sustained native
overlap. That requires a separately authorized prospective schedule, with
intersections and deferrals recorded even if their counts are zero.
