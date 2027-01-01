# Stable actor and detached shadow learner

R3.3 serves one fixed actor while an independently owned candidate learns from
arrived training events or consolidates a detached state snapshot. Both existing
NumPy learners use the same runtime, their own native diagnostics and unchanged
training equations. This increment adds no promotion policy or performance claim.

## Structure and ownership

```text
src/core/actor_ports.py        owned-fork port and versioned result records
src/app/actor_shadow.py        stable serving, exclusive candidate operations
tests/test_actor_shadow.py    concurrency, ownership, budgets and native parity
docs/actor-shadow-runtime.md  supported use and extension boundaries
docs/adr/ADR-0200-own-stable-actor-and-shadow-forks.md
```

`ForkableLearner` extends the existing `NativeLearner` port with `fork()`: return
an independent complete model and the same native training policy. It does not
change the old port. NumPy adapters reuse their existing owned constructors to
copy the entire model graph, including topology, aliases, traffic, chemistry,
RNG/replay channels and configuration. They retain learning and inference rates.

Construction requires a trusted source that remains quiescent while it is forked.
The runtime owns two distinct forks and exposes neither mutable learner handle.
An identity check refuses a fork returning its source or the same object for
actor and candidate. A malicious custom fork that shares nested model state is
outside this trusted port contract; implementors must prove full state ownership
with native tests. This is not arbitrary Python object graph certification.

`StableActor` returns `VersionedPrediction(actor_version, prediction)` and detached
`VersionedState`. It serializes its private learner's prediction/snapshot calls
with one lock and copies input/output payloads. The candidate uses a different
lock. Training and consolidation never acquire the actor lock or mutate its model.
Returned arrays, payloads and snapshots can be edited without changing either
owned model. The supplied source can also change after construction independently.

Version names are nonempty distinct actor/candidate identifiers. The actor's
version remains fixed throughout this runtime's lifetime. These names identify
local outputs, not parameter hashes, global release permission or promotion
certificates. Candidate snapshots report base actor version, candidate version,
completed wake count, consolidation attempts and successful consolidation count.

## Arrived training and exclusive candidate operations

`record_experience`, `record_label` and `train_ready` reuse R3.2's `ExperienceInbox`.
Training still requires a train-role source with explicit permission and a matching
train-role label; both logical arrival ticks must be reached. Original duplicate,
clock, label-first, stable ordering and version/ownership rules remain intact.
No held-out scoring or final-label release is introduced.

Candidate registration, training, snapshots and consolidation have one exclusive
nonblocking gate. Concurrent or nested candidate operations raise a useful `busy`
error; the caller may defer them. They do not queue, block serving or create an
implicit background thread. Actor prediction is available throughout candidate
work. Separate actor read calls are serialized; no latency fairness, p50/p95
guarantee or serving contention scheduler is claimed before R3.5.

## Detached consolidation and failures

`consolidate(event_id, operation)` gives trusted local code a detached candidate
snapshot. It must return `ConsolidatedState(state, native_diagnostic)`. Copy its
returned state again, restore it through the native learner port, then retain an
`AppliedConsolidation` receipt. The transform receives no mutable actor/candidate
learner. An outer adapter can reconstruct its native model, run an existing sleep
operation and return that complete snapshot. CPC tests execute a real component
sleep with the existing component-test fixed downscale factor0.8, assert actual
weights change, and match the complete direct-native state and sleep clock.
Ordinary-gradient learners are not given an invented sleep algorithm.

Lifetime event IDs and `max_consolidations` bound attempted transforms, including
failed copies/transforms and malformed results. Mark an attempt before trusted
code runs; never retry it under the same ID. A pre-budget refusal consumes neither
ID nor quota. Transform failures leave the private candidate untouched and
propagate; a native restore failure may have partly changed it, so stop the
candidate. Actor serving and committed receipts remain available. No automatic
rollback is claimed; complete rollback is R3.4 work.

Wake failures propagate the inbox's read-only `stopped` status to the candidate
owner. Native cancellation/BaseException also stops the inbox after uncertain
mutation; exceptions retain their original type. The existing budget-stop phase
distinction remains: pre-update refusal stays pending, a native budget-typed
partial failure stops it, and completed late-stop work retains its identity.

## Resource limits

Use one exclusively owned `ToyBudgetSession` for the runtime. Wake-call quota and
wall/RSS checks use the existing shared native step without double counting.
Construction and consolidation use existing before-sleep/post-completion wall
and sampled RSS checks; consolidations have their own finite attempt quota.
Completed wake/consolidation receipts survive a post-check stop and cannot replay.
Count bounds include consumed IDs, so retaining history does not grow indefinitely
within the declared record limits. Payload byte size is a separate concern.

These are synchronous complete-boundary soft limits. A native call/transform may
overrun before its post-check; there is no hard preemption or allocation cap.
Reject width/replay limits and unattached RSS before constructing forks rather
than treating unsupported limits as enforced. A consolidation callback's inner
work must be configured prospectively; it does not obtain replay/data/scientific
authority from receiving a snapshot. Broad live resource sharing and supported
checkpoint cursors remain R3.5 work.

## Example

```python
from time import monotonic
import numpy as np
from src.adapters.numpy_learners import BackpropLearner
from src.app.actor_shadow import ActorShadowRuntime
from src.app.toy_execution_budget import ToyBudgetSession, ToyExecutionBudget
from src.core.backprop_mlp import BackpropMLP
from src.core.experience import Experience, ExperiencePermissions, LabelArrival, LogicalClock

features = np.array([[0.3, -0.2], [-0.5, 0.4]])
targets = np.array([[1.0], [0.0]])
source = BackpropLearner(BackpropMLP(2, 4, seed=23), learning_rate=0.03)
clock = LogicalClock()
runtime = ActorShadowRuntime(
    source, actor_version="actor-0", candidate_version="candidate-0", clock=clock,
    budget=ToyBudgetSession(ToyExecutionBudget(max_training_updates=1), monotonic),
    max_experiences=4, max_consolidations=0,
)
before = runtime.actor.predict(features)
runtime.record_experience(Experience("s1", "e1", 1, "actor-0", features, "train",
                                     ExperiencePermissions(training=True)))
runtime.record_label(LabelArrival("label-1", "s1", "e1", 3, "actor-0", targets))
clock.advance_to(2)
assert runtime.train_ready() == ()
clock.advance_to(3)
runtime.train_ready()
after = runtime.actor.predict(features)
assert before.actor_version == after.actor_version == "actor-0"
np.testing.assert_array_equal(before.prediction, after.prediction)
candidate = runtime.candidate_snapshot()  # no promotion has occurred
```

## Verification and extension

```powershell
python -m pytest -q tests/test_actor_shadow.py tests/test_experience_inbox.py tests/test_numpy_learner_ports.py
python -m ruff check src tests scripts
python -m ruff format --check src/core/actor_ports.py src/app/actor_shadow.py src/app/experience_inbox.py src/adapters/numpy_learners.py tests/test_actor_shadow.py
python -m mypy --platform win32 --no-incremental
python -m mypy --platform linux --no-incremental
```

No dependency, environment variable, remote service or new scientific experiment
is required. Tests pause partial candidate wake/restore and real detached native
sleep with Events; concurrent read futures finish while candidate work is paused.
They use bounded waits and no timing sleeps. Native fixtures preserve seed23,
rates0.03/0.2, width4 and inference2; comparison is exact engineering parity.

The repeated-refusal test suspends 128 synthetic proposals after the
first element changes in a detached copy. Two actor reads finish before
each release, including on all 96 failures. Duplicate proposals cannot
consume another attempt. The 32 successful operations have exactly the
expected receipt numbers. After the quota is spent, an arrived update
still advances the candidate while the actor keeps its original version.

Every 32 attempts the test checks weak references after collection.
This establishes that the observed proposal objects can be reclaimed.
It measures neither total process memory nor sustained throughput.
Production learners, promotions and multi-process recovery have separate
qualification requirements.

App depends on core contracts and existing app inbox/budget; native outer adapters
depend on core. No infra dependency is added. Extend with another conforming owned
fork adapter and its complete-state/policy tests. R3.4 must add acceptance policy,
atomic full actor/cache/state swaps and rollback before a candidate can be served;
R3.5 handles contention. Preserve all arrival/role/duplicate/failure gates.


## Compatible R3.4b serving composition

Default `StableActor` behavior remains fixed. Optionally pass a `PromotableActor` as `actor=` at construction, with matching initial actor version. Candidate base version is now explicitly frozen; promotion never relabels old inbox work. `with_candidate_snapshot(operation)` holds the same exclusive candidate gate through a trusted callback over detached state. Serving takes no candidate gate. The serving controller supplies matched guard issuance/exact generation binding/atomic complete rollback; see [serving promotion](serving-promotion.md). After promotion start a fresh candidate runtime from an independent full new actor copy and matching native policy; the previous candidate remains tied to its old base.


## Compatible R3.5a admission

`train_ready()` retains full default drain behavior. Optional `max_updates=` bounds a poll; `before_each_update=` leases an exact-bool context around each eligible native update before copying its payload. Denial retains remaining ready pairs and committed receipts, and original failure poisoning/late-stop identity rules remain. Compose the runtime with [cooperative resource sharing](resource-sharing.md) for bounded actual serving calls and per-update priority/pause/resource/quota checks. These gates do not persist/restore complete cursor state or establish live latency; R3.5b/c remain required.

## Memory after the quota is full

A separate [bounded measurement](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/699#issuecomment-8274524551)
used a two-feature, three-class perceptron. Of 256 proposed operations,
192 failed and 64 committed unchanged state. The next 8,192 requests
alternated duplicate and fresh identifiers. Each was refused before a
new proposal ran. At every 256-request boundary the candidate cursor
matched the full-quota snapshot except for the expected revision.
All 8,449 actor reads returned the original prediction. A final ordinary
TRAIN example still updated the candidate.

Process RSS was 34,152,448 bytes at the first full boundary and
34,279,424 at the last. Across 414 samples, including the initial fill,
the peak was 34,336,768 bytes. That was 180 KiB above the first boundary,
within the 8 MiB allowance and 128 MiB absolute limit. The run took
0.625 seconds against a 30-second cap. This covers short, sequential
refusals with a fixed learner. It leaves long-duration memory growth
and recovery across process restarts untested.

Use a fresh output path for the measurement.

```powershell
python -B -m scripts.measure_consolidation_refusals --output refusal-report.json
```

## Delayed and corrupted feedback during serving

In the [single paired run](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/726#issuecomment-8275118880),
the promotion guard refused the corrupted candidate ten times in a row.
It first accepted the candidate again at packet 104, after 24 more updates
following the block of reversed new labels. Both arms published once at
packet 192 and classified all four serving examples correctly. The corrupted
arm ended with less accurate probabilities on both tasks.

The worker signaled just before timing each native training call.
**None of the 384 shared requests overlapped a native update.** Each request
started after its corresponding update ended. This run measured serving
after the start signal and leaves latency during a native update unknown.

### What changed between the two streams

The [runner](../scripts/run_mixed_feedback.py) ran clean feedback first,
then corrupted feedback. Each arm began from a fresh copy of the same
seed-23 NumPy backprop model with two inputs, four hidden units, one output
and learning rate 0.15. One worker updated one candidate throughout each
arm. Every packet contained a negative and a positive example on each
axis. The old task used the first coordinate and the new task used the
second. The active coordinate had magnitude 0.8 and the other was zero.

The corrupted stream reversed both new labels on packets 17–80 inclusive
and flipped the negative old label on packets 16, 96, 112, 128, 144, 160,
176 and 192. That changed 128 new labels and eight old labels out of 768
per arm. The label delays and every controller action matched. The periodic
reference (period 2) waited at observation tick `10 × packet` and requested
one update when the label arrived 2, 4 or 6 ticks later in rotation. Every
fourth arrival met an active serving lease. All 48 deferrals per arm were
followed by one admitted update each at the same logical tick. Both arms
reached tick 1,926 with 432 returned decisions, 192 completed updates,
and zero replay or sleep work. Each arm completed without a timeout,
a missing update or a failed request.

### Guard decisions and publication

Every eight updates the candidate and original actor faced the same
two signs per task at magnitude 0.7. Utility is one minus the mean squared
probability error against labels 0 and 1. The original scored 0.75 on each
task throughout. The candidate needed at least 0.50 on the new task, zero
or better gain against the original on that task and zero loss on the old
task. The guard also checked numerical validity, actions, prediction time
and serialized state size.

The table shows every check. “Gain” means the candidate fell below the
original on the new task. “Both” means it also fell below 0.50. The clean
arm passed all 24 checks. The corrupted arm passed 14, first failed at
packet 24 and reached its lowest measured new utility at packet 80.
At packets 88 and 96 it cleared the absolute floor while still trailing
the original. Old utility always exceeded 0.75.

| Packet | Clean old | Clean new | Corrupted old | Corrupted new | Corrupted decision |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 8 | 0.804165 | 0.751344 | 0.804165 | 0.751344 | Pass |
| 16 | 0.849342 | 0.760590 | 0.842991 | 0.759744 | Pass |
| 24 | 0.888277 | 0.783291 | 0.875992 | 0.747631 | Gain |
| 32 | 0.920760 | 0.819884 | 0.906612 | 0.718355 | Gain |
| 40 | 0.945763 | 0.863344 | 0.933192 | 0.667384 | Gain |
| 48 | 0.963336 | 0.903271 | 0.953978 | 0.596583 | Gain |
| 56 | 0.974925 | 0.933658 | 0.968654 | 0.516440 | Gain |
| 64 | 0.982393 | 0.954444 | 0.978363 | 0.439410 | Both |
| 72 | 0.987240 | 0.968086 | 0.984652 | 0.372742 | Both |
| 80 | 0.990462 | 0.977025 | 0.988768 | 0.318063 | Both |
| 88 | 0.992668 | 0.982985 | 0.982543 | 0.526092 | Gain |
| 96 | 0.994223 | 0.987060 | 0.979710 | 0.706083 | Gain |
| 104 | 0.995351 | 0.989921 | 0.983438 | 0.824977 | Pass |
| 112 | 0.996190 | 0.991982 | 0.986232 | 0.893918 | Pass |
| 120 | 0.996827 | 0.993504 | 0.989992 | 0.934875 | Pass |
| 128 | 0.997322 | 0.994651 | 0.991580 | 0.955490 | Pass |
| 136 | 0.997713 | 0.995534 | 0.993661 | 0.969984 | Pass |
| 144 | 0.998026 | 0.996224 | 0.994359 | 0.977051 | Pass |
| 152 | 0.998280 | 0.996772 | 0.995578 | 0.983353 | Pass |
| 160 | 0.998489 | 0.997214 | 0.995875 | 0.986213 | Pass |
| 168 | 0.998663 | 0.997574 | 0.996668 | 0.989492 | Pass |
| 176 | 0.998809 | 0.997871 | 0.996776 | 0.990786 | Pass |
| 184 | 0.998933 | 0.998119 | 0.997340 | 0.992736 | Pass |
| 192 | 0.999039 | 0.998327 | 0.997350 | 0.993354 | Pass |

The runner discarded 23 early passes in the clean arm and 13 in the
corrupted arm. The same candidate kept learning through refusals. All
384 timed reads per arm served the original prediction of 0.5 for every
input. Each source stayed unchanged. Only the last check published
`mixed-updated` at generation 1. The next request verified the new
actor and its state. Thus the first renewed pass at 104 describes the
candidate, while the serving model changed only at 192.

### Served predictions and paired outcomes

Training, guards and serving used different magnitudes on the same axes.
Each row below uses two serving inputs at ±0.6. The values under −0.6 and
+0.6 are predicted probabilities of class 1. A probability of 0.5 counts
as a positive prediction. Utility uses the same one-minus-Brier rule as
the guard.

| Served state | Task | −0.6 | +0.6 | Accuracy | Utility |
| --- | --- | ---: | ---: | ---: | ---: |
| Initial, both arms | Old | 0.500000 | 0.500000 | 1/2 | 0.750000 |
| Initial, both arms | New | 0.500000 | 0.500000 | 1/2 | 0.750000 |
| Clean, published | Old | 0.040847 | 0.959153 | 2/2 | 0.998332 |
| Clean, published | New | 0.054429 | 0.945571 | 2/2 | 0.997037 |
| Corrupted, published | Old | 0.076657 | 0.948230 | 2/2 | 0.995722 |
| Corrupted, published | New | 0.121816 | 0.918887 | 2/2 | 0.989291 |

Corrupted minus clean terminal accuracy was zero on each task. The utility
differences from unrounded values were −0.002610 on old and −0.007747 on
new. This one pair combines both types of corruption and reuses the same
four serving inputs. It cannot separate their effects or establish a
generalization or long-term recovery rate.

### Request timing and cost

Each row contains 192 completed four-input calls. Times are microseconds,
using nearest ranks for the percentiles. Idle reads preceded label arrival.
Shared reads followed the worker signal. The final generation check was a
separate, untimed call, bringing each arm to 385 serving calls.

| Feedback | Request window | p50 | p95 | p99 | Maximum |
| --- | --- | ---: | ---: | ---: | ---: |
| Clean | Idle | 38.3 | 72.9 | 98.4 | 141.5 |
| Clean | Shared | 51.7 | 88.1 | 121.4 | 238.6 |
| Corrupted | Idle | 34.2 | 62.0 | 94.8 | 101.1 |
| Corrupted | Shared | 47.2 | 89.7 | 125.0 | 137.8 |

Pairing by packet, shared reads took longer in 132 of 192 clean pairs
and 123 of 192 corrupted pairs, with one tie in the corrupted arm.
Nearest-rank p50 increases were 10.6 and 5.5 µs respectively. The smallest
gap from native completion to shared request start was 23.0 µs clean
and 24.6 µs corrupted. The [overlap check](../src/core/serving_latency.py)
requires a positive intersection in the same block. Both overlap counts
were zero, so all overlap percentiles and maxima are unavailable. Scheduling
and the fixed arm order limit timing comparisons.

| Feedback | Elapsed seconds | Sum of 192 native call times (ms) | Cumulative peak RSS (bytes) | Cumulative samples |
| --- | ---: | ---: | ---: | ---: |
| Clean | 1.131865 | 40.3366 | 41,820,160 | 1,079 |
| Corrupted | 1.090658 | 36.2642 | 42,889,216 | 2,157 |

Total elapsed time was 2.223733 seconds. A single process sampler started
at 37,871,616 bytes and targeted 10 ms intervals across both arms. The
second peak includes the first arm. The limits were 30 seconds per arm
at cooperative checkpoints and 256 MiB sampled RSS, with two seconds each
for the start signal and worker result. The largest observed candidate
prediction time across all guards was 76.0 µs (60 ms limit). The candidate
snapshot size was always 689 bytes (65,536-byte limit).
The short run cannot establish production uptime, crash recovery, tail
latency under native contention or stable memory over a long deployment.

The original local `mixed-726.json` is 542,237 bytes under a 2 MiB cap.
Its SHA-256 is
`99a0c7bea51f8b846f7c25880a7e809c20373566115804fba70b9271b844bd63`.
The runner at commit
`b585c5eb670361f2e7aaf21188a08103878d6299` defines the protocol.
No additional attempt was permitted after this pair.

## Concurrent serving after the consolidation quota filled

**The actor returned its original prediction in all 410,080 reads.**
In the [single CPU run for #743](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/743#issuecomment-8275728600),
one reader and one writer both made progress in every five-second window.
The writer received 7,625,826 expected refusals. After the reader stopped,
one delayed TRAIN label still triggered a candidate update.

The [runner](../scripts/measure_consolidation_refusals.py) filled the quota
of a two-feature, three-class perceptron with 256 distinct IDs. The quota
counted 192 deliberate proposal failures and 64 commits of unchanged
state, one on every fourth attempt. The writer then alternated old IDs
with fresh ones across all twelve windows. It saw 3,812,913 duplicate-ID
errors and 3,812,913 quota errors. No further proposal ran.

### Reader and writer progress

Each row pairs completed reads and refusals in the same window. The last
column gives process RSS at the following checkpoint. Refusal counts include
both kinds of error.

| Window | Seconds | Actor reads | Refusals | RSS after window (bytes) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.000 | 34,879 | 600,052 | 33,890,304 |
| 2 | 5.000 | 33,344 | 607,058 | 33,894,400 |
| 3 | 5.031 | 35,108 | 609,993 | 33,894,400 |
| 4 | 5.000 | 33,271 | 608,950 | 33,894,400 |
| 5 | 5.000 | 32,649 | 594,537 | 33,894,400 |
| 6 | 5.047 | 34,194 | 652,266 | 33,894,400 |
| 7 | 5.000 | 34,560 | 591,403 | 33,894,400 |
| 8 | 5.016 | 33,683 | 727,822 | 33,894,400 |
| 9 | 5.000 | 35,073 | 694,862 | 33,898,496 |
| 10 | 5.000 | 32,915 | 638,347 | 33,898,496 |
| 11 | 5.000 | 35,811 | 604,281 | 33,902,592 |
| 12 | 5.000 | 33,159 | 696,255 | 33,841,152 |

The windows account for 408,646 reads and every refusal in 60.094 seconds.
The [reader](../scripts/consolidation_pressure.py) could also serve during
startup, checkpoints and shutdown. Another 1,177 reads outside the window
counters brought the concurrent total to 409,823 in
60.188 seconds including startup and shutdown. The 256 fill reads and
one final read bring the full count to 410,080. Every attempt returned
version `actor` and the exact uniform three-class prediction for
`[1.0, -1.0]`.

At all twelve checkpoints the candidate matched the full-quota snapshot.
The cursor retained the same IDs and receipts. Only its revision advanced,
from 256 to 7,626,082, once per refusal. The reader stopped within the
two-second join allowance. After that, one example at logical tick 1
and its class-2 label at tick 3 produced one wake receipt, one training
example and one mistake update. The serving and source models both
retained their initial state.

### Limits and receipt

The complete run took 60.219 seconds against a 90-second budget checked
at cooperative boundaries. Neither side reached the 20 million call cap.
Process RSS started at 33,075,200 bytes and reached 33,726,464 bytes when
the quota filled. Across 1,611 samples the observed peak was 33,902,592
bytes, 172 KiB above that first boundary. Both the 128 MiB absolute limit
and the 8 MiB growth limit held. The last boundary was 112 KiB above the
first. Sampling targeted 5 ms and included explicit checks and the fill
phase. Shorter peaks could have gone unseen.

These counts establish progress by both threads within each window.
They cannot show that individual calls overlapped, bound the longest wait,
or establish scheduler fairness, uptime, long-term memory stability or
recovery after restart.

The original local `pressure-743.json` contains 2,461 bytes under a 32 KiB
cap. Its SHA-256 is
`5cc255529ceaf1529f2b4d646d54fba9fde1b8072514e382310ccb015cc9c20e`.
The frozen runner used `--concurrent` at
`8310253f854c30d0cad35a93a4c5cdd87263b0b6`. The measurement was never repeated.
