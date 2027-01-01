# All 64,000 reads met the deadline during delayed feedback

The clean and adverse arms both met the [frozen overlap criterion](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/927#issuecomment-8278052065).
Reads and native updates overlapped in **all eight 39.9 s windows of each arm**.
The slowest read took 31.5546 ms against a 40 ms response budget.
Exposure was sparse. Of 32,000 reads per arm, 189 clean and 215 adverse
shared positive time with an update. Neither arm deferred an update because
a read held the gate.

The adverse arm rejected 12 candidates in four groups. Each group ended
in a later guard pass. Only the last candidate could enter service. Both
arms served that version, then restored the original. The adverse candidate
made as many correct endpoint decisions as the clean candidate, with lower
utility on both tasks.

This was one fixed-order CPU simulation for [#927](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/927).
The [prospective protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/2d5aa7d748b7d9c760cd4ba1b5475f4ad13a0c27/docs/long-feedback-pair.md)
used source `2d5aa7d748b7d9c760cd4ba1b5475f4ad13a0c27`. The [short pair](scheduled-feedback.md)
had no positive native intersections. The longer pair changed the arrival
cadence, update size and exposure to label errors together. It cannot isolate
the effect of any one change.

The clean arm ran first. Each arm began with a fresh copy of the same
seed-855 network with two inputs, four hidden units and one output. The
initial digests matched. Each reader used the same four queries throughout
its arm. A single budget covered all eight clock segments. The adverse arm
changed the [scheduled TRAIN labels](long-feedback-schedule.md#maximum-work).
Host load, caches and allocation could also vary between arms.

Across the pair, 404 reads touched 201 updates for 20.6947 ms. More than
99% of reads ran outside those intersections. The open contention question
is how quickly the writer can proceed after a serving request denies
admission.

## Response deadlines and service times

Each arm issued 32,000 four-row requests at fixed 9.975 ms intervals. The
[reader](../src/app/segmented_serving.py) kept the original due times across
[all eight segments](segmented-serving.md). All requests returned and passed
their version and prediction checks. A response misses its budget above 40 ms
from due time.

Response time includes both the wait to start and the service interval.
The table groups reads by whether service intersected a native update for
a positive duration. Times are in ms. Percentiles use nearest rank within
each population. Each row counts a read once, even if it met multiple calls.

| Arm | Reads | Count | Response p50 / p95 / p99 / max | Service p99 / max | Misses |
| --- | --- | ---: | ---: | ---: | ---: |
| clean | All | 32,000 | 7.7771 / 14.7872 / 15.5876 / 30.6231 | 0.1775 / 0.6681 | 0 |
| clean | Overlap | 189 | 9.8296 / 23.2641 / 27.1806 / 29.7241 | 0.1237 / 0.1283 | 0 |
| clean | Other | 31,811 | 7.7634 / 14.7728 / 15.4908 / 30.6231 | 0.1776 / 0.6681 | 0 |
| adverse | All | 32,000 | 7.7828 / 14.8086 / 15.6831 / 31.5546 | 0.1778 / 1.8873 | 0 |
| adverse | Overlap | 215 | 10.2824 / 23.8411 / 27.4613 / 29.2865 | 0.1177 / 0.1705 | 0 |
| adverse | Other | 31,785 | 7.7607 / 14.7832 / 15.6026 / 31.5546 | 0.1778 / 1.8873 | 0 |

Overlapping reads had higher response tails even though the p99 service
time was lower. Whether a read overlaps depends on when it actually starts,
so the gap cannot be attributed to training. The longest responses in
both arms came from reads outside the overlap cohort.

| Arm | Delay from due to start, p50 / p95 / p99 / max (ms) | Service, p50 / p95 / p99 / max (ms) |
| --- | ---: | ---: |
| clean | 7.6605 / 14.6744 / 15.4561 / 30.5257 | 0.0977 / 0.1484 / 0.1775 / 0.6681 |
| adverse | 7.6657 / 14.6874 / 15.5694 / 31.4231 | 0.0998 / 0.1491 / 0.1778 / 1.8873 |

### Which service intervals touched training?

For each read and native call, take the later start and the earlier return.
Count the intersection only if the latter is strictly later. A call can
intersect several reads. The 189 clean pairs involved 189 distinct reads
and 98 of 512 updates. The 215 adverse pairs involved 215 reads and 103
of 512 updates. All 512 native calls in each arm had positive duration.

The clean intersections totaled 9.9560 ms, or 1.744% of native time and
0.377% of service time. The adverse intersections totaled 10.7387 ms,
or 2.019% and 0.402%, respectively. The two read fractions were 0.591%
and 0.672%. The predeclared criterion establishes repeated exposure across
the interval. It does not measure simultaneous execution on CPU cores.

Each row below clips intersections to the physical window starting at the
left edge and excluding the right edge. Times are seconds from each arm's
reader origin. The cells count distinct reads / distinct native updates /
shared ms. A read or update touching two windows can count in both.
Native starts were identical by window. No native call started or overlapped
service beyond the eight windows.

| Wall interval (s) | Starts per arm | Clean reads / calls / ms | Adverse reads / calls / ms |
| --- | ---: | ---: | ---: |
| 0.0–39.9 | 67 | 9 / 5 / 0.5376 | 3 / 2 / 0.1817 |
| 39.9–79.8 | 66 | 8 / 4 / 0.3888 | 24 / 14 / 1.3579 |
| 79.8–119.7 | 67 | 8 / 4 / 0.4560 | 15 / 7 / 0.7243 |
| 119.7–159.6 | 66 | 17 / 8 / 0.7391 | 9 / 4 / 0.3969 |
| 159.6–199.5 | 67 | 29 / 11 / 1.2559 | 27 / 11 / 1.1370 |
| 199.5–239.4 | 66 | 49 / 27 / 2.9020 | 46 / 22 / 2.5379 |
| 239.4–279.3 | 67 | 49 / 27 / 2.6136 | 51 / 23 / 2.4099 |
| 279.3–319.2 | 46 | 20 / 12 / 1.0630 | 40 / 20 / 1.9931 |

### Which requests had the longest responses?

Here each group contains 4,000 requests assigned by **due index**, regardless
of when the calls ran. Cells show overlapping reads / response p99 / maximum
response in ms. The counts agree for both groupings. The definitions
can diverge when a read starts late or crosses a boundary.

| Due slots, inclusive | Clean | Adverse |
| --- | ---: | ---: |
| 0–3999 | 9 / 15.4017 / 16.3236 | 3 / 15.4136 / 16.5820 |
| 4000–7999 | 8 / 15.4018 / 19.3958 | 24 / 15.4588 / 17.6124 |
| 8000–11999 | 8 / 15.4198 / 18.9407 | 15 / 15.5114 / 20.3408 |
| 12000–15999 | 17 / 15.7687 / 23.4563 | 9 / 15.5929 / 23.9946 |
| 16000–19999 | 29 / 15.5981 / 25.8065 | 27 / 15.7426 / 24.2539 |
| 20000–23999 | 49 / 15.6345 / 24.9327 | 46 / 16.0299 / 29.2865 |
| 24000–27999 | 49 / 16.6416 / 30.6231 | 51 / 18.1069 / 31.5546 |
| 28000–31999 | 20 / 15.6865 / 30.3652 | 40 / 16.4491 / 30.6039 |

The seventh group had the largest p99 and maximum response in both arms.
The adverse p99 in that group was 18.1069 ms. The maximum of 31.5546 ms
left 8.4454 ms to the declared limit.

## Feedback timing and gate priority

The [writer](long-feedback-writer.md) waited once after each observation and
requested a single update at label arrival. Service overlapped 15 wait decisions
in the clean arm and 33 in the adverse arm. The admitted decision phases intersected
service 241 and 245 times. These phases include admission and bookkeeping
around the shorter native call.

The gate charged **zero** `serving_active` denials. Neither arm used the
conditional second poll. Its 100 ms logical offset therefore has no observed
retry tail. A read can start after an update is admitted, so positive time
intersections coexist with zero denials at admission. This pair
leaves the live denial and retry path unmeasured.

Each positive intersection concerns the measured interval around
`train_batch`. An admitted decision can meet service outside that interval.
Calls sharing only a boundary contribute zero duration. All eight windows
had zero denials and zero later admissions in both arms.

### Logical delay and actual registration

Each arm recorded 512 observations 600 ms apart on the planned clock. The
cyclic delays were 2, 4 and 6 ticks of 25 ms. Every update followed the
associated label registration. Even without a deferral, late observation
and label handlers could compress or stretch the elapsed delay.

Registration happens inside timed phases. The lower bound is label start
minus observation return. The upper bound is label return minus observation
start. Each cell gives the median lower bound / median upper bound in ms /
number of packets whose **upper** bound was below the nominal delay.

| Planned delay (ms) | Packets per arm | Clean | Adverse |
| ---: | ---: | ---: | ---: |
| 50 | 171 | 44.5907 / 50.2914 / 76 | 44.7669 / 50.5107 / 69 |
| 100 | 171 | 93.1520 / 99.2468 / 89 | 93.0774 / 99.0399 / 93 |
| 150 | 170 | 151.5046 / 156.8455 / 61 | 150.6566 / 156.7840 / 71 |

In each arm 305 lower bounds fell short of the nominal interval. Only
226 clean and 233 adverse upper bounds were also below nominal. The other
79 and 72 cases with a short lower bound remain ambiguous. The smallest
lower bounds were 39.0747 and 32.3808 ms, respectively.

Each line below uses 512 packets per arm. Due times stay fixed when the
writer is late. All values are p50 / p95 / p99 / maximum in ms.

| Timed gap | Clean | Adverse |
| --- | ---: | ---: |
| Observation start minus due | 8.0171 / 15.3524 / 16.0925 / 16.4031 | 8.4741 / 14.8388 / 16.0635 / 23.7302 |
| Label start minus due | 8.2176 / 15.2476 / 15.9449 / 16.7754 | 8.2853 / 15.3074 / 16.1460 / 16.6762 |
| Paid decision start minus its due time | 11.2704 / 18.6618 / 21.3450 / 21.8526 | 11.2531 / 18.7145 / 20.4020 / 21.8091 |
| Native start minus label return | 6.3708 / 13.9694 / 15.5494 / 22.8520 | 6.3902 / 13.3884 / 15.2467 / 16.6549 |
| Native start minus label due | 17.7571 / 30.0353 / 34.2876 / 40.6487 | 17.5131 / 28.9784 / 33.5173 / 35.3811 |
| Native duration | 1.1339 / 1.5746 / 1.7004 / 1.8981 | 1.0627 / 1.4407 / 1.6900 / 3.9354 |

The 40 ms response budget applies to reads. A clean update began as much
as 40.6487 ms after the nominal label time. The longest label-to-native
gap measured from the actual label phase return was 22.8520 ms.

Group packets by their original **label due** window. The cells give the
count definitely shorter than planned / p99 label-start lateness / p99
native-start lateness relative to label due, in ms. With no deferrals, all
of these cohorts paid one update per packet.

| Window | Packets per arm | Clean | Adverse |
| ---: | ---: | ---: | ---: |
| 1 | 67 | 41 / 16.5200 / 17.7337 | 40 / 16.4615 / 18.4017 |
| 2 | 66 | 37 / 16.0405 / 19.5157 | 40 / 16.6762 / 21.8201 |
| 3 | 67 | 35 / 16.7754 / 40.6487 | 33 / 16.5904 / 23.1444 |
| 4 | 66 | 36 / 16.2216 / 24.9237 | 33 / 15.6857 / 26.3281 |
| 5 | 67 | 25 / 15.5907 / 30.5151 | 26 / 16.2266 / 28.5108 |
| 6 | 66 | 24 / 15.7761 / 30.2209 | 23 / 15.7734 / 33.5173 |
| 7 | 67 | 19 / 15.9449 / 38.2276 | 21 / 16.1460 / 35.2869 |
| 8 | 46 | 9 / 15.3445 / 36.3693 | 17 / 15.8191 / 35.3811 |

## Four refusal episodes under corrupted labels

Each packet repeated the four TRAIN rows 1,024 times. The adverse schedule
flipped the two new labels on packets 17–48, 145–176, 273–304 and 401–432.
Outside those bursts it flipped the old negative label on 34 multiples of
eleven. The resulting 262,144 new and 34,816 old inversions are included
in the TRAIN charges. Repetitions supply no independent examples.

The [guard policy](scheduled-feedback.md#publication-and-recovery) requires
new utility of at least 0.5, a nonnegative gain over the actor and no old-task
drop. The policy also requires safe actions, valid numerics, candidate
prediction time at most 60 ms and serialized size at most 65,536 bytes.
Every gain check compares the candidate to the original serving model.
An earlier private pass never changes that reference.

The fixed guard checked two old and two new examples every eight updates.
All 64 clean checks passed. The adverse candidate passed 52 and failed 12.
Every refusal failed the new-task gain check. Six also failed the new-task
utility floor. None reflected the serving gate. Each recovery below ends
at the first pass following a contiguous run of refusals. The two distances
count completed updates from the first and last refusal, respectively.

| Refused packets | Also below utility floor | First later pass | From first | From last |
| --- | --- | ---: | ---: | ---: |
| 32, 40, 48, 56 | 48 | 64 | 32 | 8 |
| 168, 176 | 176 | 184 | 16 | 8 |
| 288, 296, 304 | 296, 304 | 312 | 24 | 8 |
| 416, 424, 432 | 424, 432 | 440 | 24 | 8 |

The first recovery at 64 preceded three further refusal runs. All ten
checks from 440 through 512 inclusive passed. The writer discarded
63 earlier clean approvals and 51 earlier adverse approvals. None of those
tickets changed the live actor. A pass establishes recovery on the guard
examples only.

## Which model answered requests?

The final guard at packet 512 passed in each arm. The [writer](../scripts/long_feedback_writer.py)
published generation 1 by +311 s and began rollback no earlier than
+314 s using the original receipt. Generation 2 reused the initial
version and matched its model digest. Both arms retained the +320 s tail.

For a stable interval, require the entire service call to fit before commit
start, from commit return through rollback start, or after rollback return.
A call crossing a transition stays in the response totals but cannot
establish either neighboring version. The due time cannot identify the
version served.

| Arm | Base before | Candidate in service | Original restored | Transition | Stable deployment (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 30,759 | 721 | 520 | 0 | 7.1738980 |
| adverse | 30,758 | 722 | 520 | 0 | 7.1932463 |

The stable deployment interval includes idle time. Each four-row live call
matched the expected prediction for its reported version at magnitude 0.59.
The producer verified the snapshot before rollback, waited for the rollback
boundary, then checked the restored snapshot and digest.

These absolute monotonic timestamps preserve the version boundaries.
Subtract the end of commit from the start of rollback to recover the
deployment interval above. They are nanoseconds on the process clock.

| Arm | Commit start | Commit return | Rollback start | Rollback return |
| --- | ---: | ---: | ---: | ---: |
| clean | 323541164369500 | 323541167746600 | 323548341644600 | 323548341666100 |
| adverse | 323861436571100 | 323861439147500 | 323868632393800 | 323868632414700 |

### Old and new utility

The [detached reader](../scripts/run_scheduled_feedback.py) scored the four
saved states after both arms had finished. The live query used magnitude
0.59, TRAIN used 0.82 and guards used 0.73. Each detached task has four
rows in order −0.64, +0.64, −0.68, +0.68 on its axis. The target is one
at positive coordinates. The decision threshold is ≥0.5 and utility is
one minus the mean squared probability error. Only the displayed values
are rounded. Rows combine states only where the scores matched exactly.

| Arm and state | Axis | Correct | Utility | Probabilities in row order |
| --- | --- | ---: | ---: | --- |
| Both, initial and final | old | 4/4 | 0.784773092700 | 0.464752341, 0.535247659, 0.463097264, 0.536902736 |
| Both, initial and final | new | 2/4 | 0.750000000000 | 0.500000000, 0.500000000, 0.500000000, 0.500000000 |
| clean, candidate and deployed | old | 4/4 | 0.999902815090 | 0.010705707, 0.989294293, 0.008930715, 0.991069285 |
| clean, candidate and deployed | new | 4/4 | 0.999908478384 | 0.010412588, 0.989587412, 0.008638359, 0.991361641 |
| adverse, candidate and deployed | old | 4/4 | 0.996843455222 | 0.078524144, 0.973771948, 0.072288295, 0.976619889 |
| adverse, candidate and deployed | new | 4/4 | 0.994080375719 | 0.099609673, 0.942468945, 0.088471977, 0.948820930 |

Both candidates gained on both tasks and matched the deployed snapshot.
Compared with clean, adverse utility at deployment was lower by
0.003059359869 on old and 0.005828102665 on new, even at equal 4/4 accuracy.
Rollback deliberately removed the new-task improvement. The final old
and new probabilities exactly matched their initial values. These
readouts share the same axis geometry and have four examples per task.

At deployment the clean old and new gains over initial utility were
0.215129722390 and 0.249908478384. The adverse gains were
0.212070362522 and 0.244080375719. The original new predictions were
exactly 0.5, so both positive rows passed and both negative rows failed.

## Work and elapsed time

Each arm paid 512 observation waits and 512 one-update decisions. The
1,024 decisions used none of the 512 conditional opportunities. Attempted
and returned counts agreed at each recorded boundary.

| Work in one arm | Calls | Rows per call | Rows |
| --- | ---: | ---: | ---: |
| TRAIN | 512 | 4,096 | 2,097,152 |
| Live predictions | 32,000 | 4 | 128,000 |
| Guard predictions | 256 | 2 | 512 |
| Version fingerprints | 2 | 4 | 8 |
| Detached endpoints | 4 | 8 | 32 |
| All predictions | 32,262 | | 128,552 |

The pair charged 2,048 decisions, 1,024 TRAIN updates covering 4,194,304
rows and 128 guard assessments. Across all roles, the 64,524 prediction
calls covered 257,104 rows.

| Timed work (ms) | Clean | Adverse |
| --- | ---: | ---: |
| observe | 1506.0334 | 1514.4772 |
| label | 1474.2168 | 1489.6406 |
| decision | 4726.4211 | 4565.0236 |
| guard | 211.5263 | 203.2499 |
| discard | 1.3701 | 0.7034 |
| fingerprint | 0.6759 | 0.4878 |
| commit | 3.3771 | 2.5764 |
| rollback | 0.0215 | 0.0209 |
| endpoint | 0.8921 | 0.7731 |
| Active writer excluding endpoints | 7923.6422 | 7776.1798 |
| Native calls within decisions | 570.8794 | 531.9697 |
| Sum of serving intervals | 2642.7422 | 2671.0632 |

The arms took 320.2731879 and 320.2731071 s from setup through reader
join and reconciliation. Native time is inside the decision phases.
Writer and reader also overlap. Adding these costs would double-count
elapsed time. The pair clock measured 640.9143219 s, including detached
checks and a 5,420,738-byte preview. Final encoding, postflight and
writing extend beyond the serialized measurement boundary.

## Memory retained and released

Each completed packet contributes 98,304 logical TRAIN bytes. The inbox
kept 48 MiB per arm before release, or 96 MiB cumulatively over the pair.
The [handoff](long-feedback-writer.md) keeps four states and an arm ledger.
After collection, the producer required the runtime's weak reference to
clear before proceeding. RSS includes copies, telemetry, allocator state
and unrelated process memory. The producer cannot identify the resident
telemetry component from these samples.

The ledger has 66 checkpoints per arm at initialization, every eighth
update and after the join. Below are every eighth guard checkpoint and
the boundary samples. Logical MiB count the current arm's retained inputs
and targets. Setup precedes the reader origin. At release, the runtime is
gone while its ledger and detached states remain.

| Checkpoint | Logical TRAIN MiB | Clean RSS (bytes) | Adverse RSS (bytes) |
| --- | ---: | ---: | ---: |
| Setup | 0 | 38,588,416 | 52,543,488 |
| Initial | 0 | 40,783,872 | 52,547,584 |
| Guard at 64 | 6 | 48,893,952 | 60,354,560 |
| Guard at 128 | 12 | 59,133,952 | 68,317,184 |
| Guard at 192 | 18 | 67,792,896 | 76,361,728 |
| Guard at 256 | 24 | 76,648,448 | 84,807,680 |
| Guard at 320 | 30 | 85,884,928 | 93,970,432 |
| Guard at 384 | 36 | 95,014,912 | 103,247,872 |
| Guard at 448 | 42 | 103,800,832 | 112,406,528 |
| Guard at 512 | 48 | 111,329,280 | 121,249,792 |
| Post-join | 48 | 113,438,720 | 121,655,296 |
| After release | 0 | 52,543,488 | 59,510,784 |

Process RSS fell by 60,895,232 and 62,144,512 bytes from join to
release. Released RSS remained 13,955,072 and 6,967,296 bytes above the
corresponding setup. The adverse arm started after the clean arm in
the same process and retained the clean receipt.

The sampler recorded 51,488 observations, including explicit
checks and a nominal 5 ms polling thread. Starting RSS was
38,481,920 bytes. The sampled high water was **124,043,264 bytes**
(118.297 MiB), below 256 MiB. Polling can miss brief peaks.
This trace demonstrates growth within a fixed inbox and a reduction after
release. It cannot establish steady-state memory bounds.

## Provenance and admission

The freeze specified Windows x64, Python 3.11.0 and NumPy 2.4.6,
one thread each for OMP, OpenBLAS and MKL, and 8 GiB of host admission.
The measured child was PID 18912 under launcher 56956. Both the supervised
job and its parent returned 0. The supervisor observed three processes
over the job lifetime, no active processes at closure, no timeout, no
failure sidecar and zero captured console bytes.

- The watchdog observed 641.7877483 s against its 700 s allowance.
  Cleanup took 0.0982 ms after observation, within its separate 2 s limit.
  The child had a cooperative 680 s limit. Neither clock guarantees real-time
  scheduling.
- The 5,420,973-byte primary JSON fit under 20 MiB. Each 18-byte stream
  record stores the service interval, a version index and flags. The two
  streams occupied 1,152,000 packed bytes and 1,536,000
  base64 bytes within the document. These are two encodings of the same reads.
  The host log used 955 bytes. The audit and exposure summaries used
  20,753 and 68,203 bytes. Together these three used 89,911 bytes of the
  1 MiB supervisor allowance. The four retained files totaled 5,510,884
  bytes against the 22 MiB cap.
- The receipt audit returned `verified`. The supplementary calculation
  cross-checked the global intersection totals and the checkpoint series.
  Both summaries identify the same primary digest, length and worker. The
  checks establish consistency of retained fields. The release observation
  comes from the producer. Model execution and live predictions depend on
  the pinned producer and the process evidence.

Local custody directory `D:/Dev/_Temp/circadian-491-resume`. The retained primary is
`feedback-927.json`. The summaries are `feedback-927-audit.json` and
`feedback-927-exposure.json`. The process ledger is `feedback-927-host.log`.
The two packed streams are embedded in the primary.

| Object | SHA-256 |
| --- | --- |
| Primary JSON | `a8282888e1361ea449d4f28e5ede57adba9a6202e6d0779f8eb344579970c585` |
| Independent audit | `c456d72fbd23628fcfebde990e67bcdec72de1d808916233d81e413024ab5f6f` |
| Exposure summary | `a1cf9e6b4e7eef5371de62e116706c9c92b9018c6ccd167c717126c488a5fb16` |
| Host log | `d26cc57f8a4beb8836766ee1f68d731ba3b1c89694b3750a375aed5c43d286eb` |
| clean packed reads | `72dbbc521041031ed83db196b8d403a16a7356f962299c82aa1af77ff8eac826` |
| adverse packed reads | `efd9ce288c041372610925b3fcc5ab354476e7d6660ce5deb3a053365e24f916` |

The [single allowance](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/927#issuecomment-8278052065) is spent.
Fixed order, repeated examples and short publication windows leave
controller benefit under forced contention, sustained performance after a
task change, independent replication and deployment readiness open.
