# Dense and sparse costs for the same learned first move

At 300 and 3,000 units, serial sparse and dense readouts made the same
mistake. **Every development move went toward the center.** Both got 4/8
directions right at each width and neither solved an opposite-cue pair.
Dense updates took **1.470×** as long as sparse at 300 and **30.655×**
at 3,000 in this fixed order. Moving from 300 to 3,000 units changed no
development action.

[Issue #924](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/924) prepared
the software. [Issue #937](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/937)
used the single approved CPU attempt under the
[frozen protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/4d464cf3efaacb5394a801805c84f97e407fff32/docs/dense-cue-readout.md).
One 300-unit comparison and one 3,000-unit comparison ran in the same process.

## Why both methods missed every adjacent goal

From -1 both arms moved right. From +1 both moved left. All 32 steps
ended at zero with zero reward and left the episode active. Each arm
got 2/4 directions right for each goal and 0/4 cue pairs fully right at
each width. Its four correct directions pointed toward the farther goal.
All four attempts to reach an adjacent goal failed. Each arm reached
**0/8 endpoints** per width.

Switching only the cue from left to right raised the score in every pair.
**It never changed a decision.** Even the closest miss, at 3,000 units
after delay four, stayed on the wrong side of the frozen zero threshold.
The result ties a constant direction on the balanced split. The earlier
[delayed instruction comparison](partition-cue-readout.md) also reported
4/8 and 0/4 for both sparse variants. Its ideal sign control remains a
separate observation.

### Signed margins for every development case

Margin is the raw score multiplied by the sign of the goal. A negative
margin marks a wrong direction here. No score tied. Each entry preserves
the precision of the reported float64 value. The last two columns apply
to both backends.

| Width | Start | Delay | Goal | Serial sparse margin | Dense margin | Move | Correct |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 300 | -1 | 4 | -2 | -0.043983311675244115 | -0.043983311675244136 | Right | No |
| 300 | -1 | 4 | +2 | 0.14658508729797842 | 0.14658508729797848 | Right | Yes |
| 300 | -1 | 6 | -2 | -0.09211369062714939 | -0.09211369062714939 | Right | No |
| 300 | -1 | 6 | +2 | 0.10532606085406528 | 0.10532606085406528 | Right | Yes |
| 300 | 1 | 4 | -2 | 0.14658508729797842 | 0.14658508729797848 | Left | Yes |
| 300 | 1 | 4 | +2 | -0.043983311675244115 | -0.043983311675244136 | Left | No |
| 300 | 1 | 6 | -2 | 0.10532606085406528 | 0.10532606085406528 | Left | Yes |
| 300 | 1 | 6 | +2 | -0.09211369062714939 | -0.09211369062714939 | Left | No |
| 3,000 | -1 | 4 | -2 | -0.006364716429313681 | -0.006364716429313681 | Right | No |
| 3,000 | -1 | 4 | +2 | 0.11606006833494548 | 0.11606006833494548 | Right | Yes |
| 3,000 | -1 | 6 | -2 | -0.054147793969222945 | -0.054147793969222945 | Right | No |
| 3,000 | -1 | 6 | +2 | 0.06815747968805577 | 0.06815747968805574 | Right | Yes |
| 3,000 | 1 | 4 | -2 | 0.11606006833494548 | 0.11606006833494548 | Left | Yes |
| 3,000 | 1 | 4 | +2 | -0.006364716429313681 | -0.006364716429313681 | Left | No |
| 3,000 | 1 | 6 | -2 | 0.06815747968805577 | 0.06815747968805574 | Left | Yes |
| 3,000 | 1 | 6 | +2 | -0.054147793969222945 | -0.054147793969222945 | Left | No |

The cue gap is the right-goal score minus the left-goal score from the
same position at the same delay. The two starts gave identical gaps
within each row. At delay six, the gap was smaller at both widths. For
example, after four ticks of delay from -1 at 3,000 units the left cue
gave a score of about +0.00636 and the right cue gave +0.11606. Both
instructions sent the agent right.

| Width | Backend | Gap after delay 4 | Gap after delay 6 |
| ---: | --- | ---: | ---: |
| 300 | Serial sparse | 0.10260177562273431 | 0.01321237022691589 |
| 300 | Dense | 0.10260177562273434 | 0.01321237022691589 |
| 3,000 | Serial sparse | 0.10969535190563179 | 0.014009685718832827 |
| 3,000 | Dense | 0.10969535190563179 | 0.0140096857188328 |

### Fit and numerical agreement

All four heads classified all six TRAIN rows correctly. For each delay below the
left goal gave a negative score and the right goal its positive counterpart.
Each listed margin therefore covers both cases at zero start. TRAIN mean
squared error fell slightly at 3,000. The development moves stayed identical.

| Width | Backend | Delay 1 | Delay 2 | Delay 3 | TRAIN MSE |
| ---: | --- | ---: | ---: | ---: | ---: |
| 300 | Serial sparse | 1.1290074135652204 | 0.7842848026187442 | 0.48595938407564826 | 0.10913790465196964 |
| 300 | Dense | 1.1290074135652206 | 0.7842848026187442 | 0.48595938407564826 | 0.10913790465196967 |
| 3,000 | Serial sparse | 1.1251703554795944 | 0.78986734413189 | 0.48800171244256035 | 0.10732186580494141 |
| 3,000 | Dense | 1.1251703554795944 | 0.78986734413189 | 0.48800171244256035 | 0.10732186580494141 |

The recorder accepted **132 tick pairs** including 18 TRAIN and 48
development comparisons per width. Both independent fits at each width
passed the coefficient and score limits with serial as reference.
All 16 action pairs agreed, with zero mismatches in position, reward or
termination after the first move.

| Width | Max state error | Max head error | Max TRAIN score error | Max development score error |
| ---: | ---: | ---: | ---: | ---: |
| 300 | 1.11022e-16 | 2.22045e-16 | 2.22045e-16 | 5.55112e-17 |
| 3,000 | 1.11022e-16 | 1.11022e-16 | 0 | 2.77556e-17 |

These are maximum absolute differences, rounded to six significant digits.
**None of the 14 trace digests matched across arms at either width.**
Both pairs of fitted heads also had different digests. At 3,000 all TRAIN scores
matched exactly despite small differences in the fitted arrays.
The [receipt audit](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/937#issuecomment-8278473587) recomputed
score differences, outcomes and cost arithmetic. For the states and heads
it checked the reported residuals and digest agreement. The receipt omits
the arrays needed to reconstruct those comparisons independently.

## What each phase cost

[Issue #564](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/564) compared
two storage formats on a fixed recurrence. The
[paired recorder](../scripts/run_dense_cue_readout.py) adds a separate
feature stream, readout fit, score and decision for each representation.

All 393 timed calls per width returned, **786 in total**. The four inner
solves returned within their four fit times. Across 28 shared prefixes the two widths used four
backend constructions, 264 recurrent ticks, 264 detached trace writes,
24 TRAIN predictions, 32 development predictions and 32 first moves.
Each backend wrote 158,400 bytes of traces at 300 units and 1,584,000 bytes
at 3,000. Every attempted write returned. The
[payload table](#work-and-memory-limits) gives the corresponding array sizes.
Sparse storage used 28,800 and 288,000 bytes for 1,200 and 12,000 edges.
The dense arrays used 720,000 and 72,000,000 bytes, respectively. The
head and intercept took 2,408 and 24,008 bytes per backend.

| Width | Sparse ticks/s | Dense ticks/s | Dense / sparse tick time | Sparse updates + copies (ns) | Dense updates + copies (ns) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 300 | 49501.24 | 33675.19 | 1.470× | 1,382,800 | 2,009,100 |
| 3,000 | 9730.93 | 317.43 | 30.655× | 7,138,700 | 208,392,300 |

Each rate uses the 66 update calls of one arm at one width. It excludes
trace writes, setup, comparison and readout. At 300 sparse setup alone
took 9.2414 ms. The sparse and dense fits took 2.1854 and 0.1214 ms.
At 3,000 the first dense tick took 15.0054 ms out of its 207.9172 ms total.
The first graph took 13.9201 ms at 300 versus 0.3141 ms at 3,000.
Setup and startup can dominate phase comparisons. The same process ran
300 then 3,000. Serial preceded dense on each tick. The fixed order leaves
initial library work and cache effects mixed with backend costs.

### Phase totals and first calls

The table reports **nanoseconds**. Counts apply separately to
each width. The totals include the first sample. The graph phase
includes shared edge and sign generation. Serial setup includes edge
admission. Dense setup writes the already validated graph into a zero
matrix. Graph, drives and state comparisons serve both arms. The step
list alternates serial then dense. The compare row covers states only.
Head and score checks sit outside the charged calls. The Windows monotonic clock reported
100 ns resolution through QueryPerformanceCounter. All recorded
phase deltas resolved above zero.

| Phase | Calls per width | 300 total | 300 first | 3,000 total | 3,000 first |
| --- | ---: | ---: | ---: | ---: | ---: |
| graph | 1 | 13,920,100 | 13,920,100 | 314,100 | 314,100 |
| drives | 14 | 295,100 | 49,900 | 671,500 | 64,600 |
| serial setup | 1 | 9,241,400 | 9,241,400 | 1,067,800 | 1,067,800 |
| dense setup | 1 | 137,900 | 137,900 | 2,400,100 | 2,400,100 |
| serial tick | 66 | 1,333,300 | 47,300 | 6,782,500 | 113,700 |
| dense tick | 66 | 1,959,900 | 74,500 | 207,917,200 | 15,005,400 |
| serial trace | 66 | 49,500 | 1,700 | 356,200 | 9,900 |
| dense trace | 66 | 49,200 | 1,300 | 475,100 | 12,100 |
| compare | 66 | 1,883,700 | 87,300 | 4,779,600 | 67,600 |
| serial fit | 1 | 2,185,400 | 2,185,400 | 233,400 | 233,400 |
| dense fit | 1 | 121,400 | 121,400 | 152,800 | 152,800 |
| serial train score | 6 | 32,700 | 15,700 | 41,000 | 9,300 |
| dense train score | 6 | 20,800 | 4,500 | 38,300 | 7,400 |
| serial development score | 8 | 65,400 | 20,200 | 170,400 | 21,600 |
| dense development score | 8 | 24,400 | 5,000 | 56,800 | 8,000 |
| step | 16 | 83,900 | 11,700 | 82,400 | 8,100 |

Charged work totaled **31.4041 ms** at 300 and **225.5392 ms** at 3,000.
The two sums account for 256.9433 ms of the recorded 296.3116 ms
cooperative elapsed time. The remaining 39.3683 ms covers monitoring,
allocation and bookkeeping outside those phases. The host observed
537.1384 ms to exit. The 240.8268 ms difference includes unseparated
startup, import, encoding, writing and exit costs. The supervisor recorded
a further 0.0519 ms of cleanup.

The process sampler recorded 1,598 observations, including phase boundaries
and nominal 5 ms samples. Absolute sampled RSS started at 30,003,200 bytes
and peaked at 107,970,560 bytes. Both widths and both storage formats
shared this process. The observations cannot isolate backend peaks or
exclude transient allocations between samples.

## Environment and retained evidence

The [prospective freeze](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/937#issuecomment-8278159321)
bound a clean detached [4d464cf3](https://github.com/OptimumAF/Circadian-Predictive-Coding/tree/4d464cf3efaacb5394a801805c84f97e407fff32)
on Windows 10.0.26300 x64 with CPython 3.11.0 and NumPy 2.4.6. The one
preflight provider metadata query reported `scipy-openblas 0.3.31.188.0`
with `USE64BITINT DYNAMIC_ARCH NO_AFFINITY`. The supervisor and recorder
both recorded `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`.
One passive protocol description matched the issue before launch.
The recorder checked declarations. Live BLAS thread counts were not sampled.

The host started on 2027-01-01 at 09:58:58.345382 UTC under an 8 GiB
admission reservation. The 45 s host limit and 2 s cleanup allowance
covered one supervised attempt. The cooperative budget was 30 s and
the sampled RSS limit was 256 MiB. Both caller and child exited zero.
The job recorded three processes with zero active at handoff. The host
observed a clean exit before the deadline and a complete capture.
The console used zero of 40,960 bytes.
The reader accepted the pinned versions and original bytes on its only
invocation. The single allowance is spent.

The supervisor, reader and receipts remain local in
`D:/Dev/_Temp/circadian-491-resume/`. The JSON limit was 256 KiB.
The host and audit receipts each had a 64 KiB budget. The lead supplied the
observed digest and caller exit to the independent reader. The supervisor
also recorded the interpreter digest.

The `924` in the filenames identifies the software child. The execution
belongs to [#937](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/937).

| Retained file | Bytes | SHA-256 |
| --- | ---: | --- |
| `cue-924.json` | 28,257 | `17c3f35510d5e3e9502c1b84de4b2b6322213a4b893b1d2d261f1456f85f3728` |
| `cue-924-host.json` | 1,250 | `3ed8ce4ab059d4f7b34b9978fdcce9cd69562e1229c5a59e1fcf952cf629c3a0` |
| `cue-924-audit.json` | 5,740 | `a95fa5bb6d2ca511774dc9591d9ad784abdaa3e73eb1d885887c62e43a3b25d2` |

| Frozen component | SHA-256 |
| --- | --- |
| Recorder | `e01f9adac6fec51831aec4ba62edf9a0cf67a633a151f29f4d363d092609cf79` |
| `watch924.py` | `d55487cc67565d7cd8bd81d14c4ee1d5f3ef4d29402d6ff6b01d2d7ddff3cf93` |
| `audit924.py` | `25b79af61badba2c1f46dcd7dbf3376c3702a1e370fb609109be17b80d3f4aa2` |
| Interpreter | `3052784f3683c2bbe95f59560eb311e75f1eac7aa5476a91bbd9fe4d2aef880a` |

The comparison used one fixed ring per width, an independent head for each
backend, cue seed 28 and a shared public split.
Every width and storage format produced the same first moves. Each case
ended for scoring after that one move. The evidence leaves recurrent weight
learning, general transfer, navigation and next-tier feasibility unresolved.
Physical checkpoint costs and larger widths remain open under [R9.7](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28).

## Frozen comparison protocol

### What is paired?

The two arms receive the same [ring and passive prefixes](../scripts/run_partition_cue_readout.py).
At widths 300 and 3,000, destination j reads sources at offsets 0, 1, 7 and 19
modulo the width, with signed weights 0.40, -0.15, 0.08 and 0.05. Build the
[serial sparse graph](../src/core/sparse_recurrence.py) first. This checks
that sources and destinations are valid and each directed pair occurs once.
Then write those edges at matrix[source, destination] in a zero float64
matrix. This orientation lets a row state project by right multiplication.
Both graphs are fixed and reused for all 14 prefixes at that width.

Start both arms at zero every case. Seed 28 supplies two fixed sign rows
for position and instruction. The encoder multiplies those rows by the
tanh of the public position divided by two and the tanh of the signed cue.
Only the first drive carries the cue. Keep position fixed throughout the
delay. Each tick computes tanh of the arm's own projection plus the shared
read-only drive. Use serial then dense, copying each successor to its own
trace row before checking agreement. This order and shared process can
affect cache residency and timings.

| Split | Starts | Delays | Goals | Prefixes | Ticks per arm per width |
| --- | --- | --- | --- | ---: | ---: |
| TRAIN | 0 | 1, 2, 3 | -2, +2 | 6 | 18 |
| Development | -1, +1 | 4, 6 | -2, +2 | 8 | 48 |

Goals vary fastest. Fit each head separately using only its six TRAIN
terminal rows, divided by the square root of the width. Use centered
sample-space ridge with penalty 0.01 and a free intercept. Freeze both
heads before development. A finite positive score moves right. A zero
or negative score moves left. Apply one movement per arm and public case.
Record each signed margin, correct direction, jointly correct opposite
cue pair and terminal outcome. A correct first direction can leave more
steps to go. All eight cases and all four cue pairs count at each width.

Require finite states at every tick, all head coefficients including the
intercept, and all TRAIN and development scores to satisfy

```text
abs(dense - serial) <= 1e-12 + 1e-12 * abs(serial)
```

Dense multiplication may accumulate in a different order. Record the
maximum absolute error by field and retain both trace and head digests
even when low bits differ. Require identical decisions even around zero.
Check positions, rewards and terminal flags exactly. A discrepancy ends
the attempt. Keep the failing location and finite differing values when
available. Never select a tolerance, tie rule or encoder from an outcome.

### Work and memory limits

| Phase | Calls per width | Both widths |
| --- | ---: | ---: |
| Shared graph and encoder | 1 | 2 |
| Backend setup | 2 | 4 |
| Public drive construction | 14 | 28 |
| Recurrent updates | 132 | 264 |
| Trace writes | 132 | 264 |
| State comparisons | 66 | 132 |
| Independent head fits | 2 | 4 |
| TRAIN predictions | 12 | 24 |
| Development predictions | 16 | 32 |
| First moves | 16 | 32 |
| Total charged calls | 393 | 786 |

The step list alternates serial then dense for each development pair of predictions.
Each fit includes one separately counted six-row solve, with four solves
total. Charge each phase before entry, including a failure, and retain
return counts and nanosecond deltas. Tick rate uses 66 ticks divided by
the sum of one backend's tick seconds in that tier. Each tick includes
projection, drive addition, activation and validation. Report trace copy,
setup, fit, score and first-step costs separately. For trace accounting,
one state costs 8N bytes for width N. Each backend writes 66 such rows
per width. Prefix allocation, hashing, summaries, sampler calls and some
validation contribute to wall time outside charged phases. Retain the
first sample of every phase. An individual zero delta is unresolved.
A nonpositive total for either tick phase invalidates the comparison.

| Array payload in bytes | 300 units | 3,000 units |
| --- | ---: | ---: |
| Directed edges | 1,200 edges | 12,000 edges |
| Graph inputs and sparse storage, each | 28,800 | 288,000 |
| Dense matrix | 720,000 | 72,000,000 |
| Two sign rows | 4,800 | 48,000 |
| One state | 2,400 | 24,000 |
| Largest drive table or one largest trace | 16,800 | 168,000 |
| Trace writes per arm across all prefixes | 158,400 | 1,584,000 |
| TRAIN terminal values per arm | 14,400 | 144,000 |
| Fitted coefficients with bias per arm | 2,408 | 24,008 |
| Gram matrix per fit | 288 | 288 |

The dense matrix takes 8 times N squared bytes and each sparse edge takes 24
bytes. Both representations coexist. Temporary products, workspaces,
hashing, initialization, Python objects and allocator costs also contribute
to process memory. Keep absolute sampled RSS separate from array payloads.
A shared peak cannot be attributed to one arm. The receipt labels attempted
and returned trace payload separately. A failed copy can write a partial row.
Attempted bytes give the upper bound and returned bytes count full writes.

### Admission and failure handling

The [original issue and freeze](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/937#issuecomment-8278159321) covered
one passive protocol description, one build-metadata query and one gated
output path. The recorder required the thread variables listed above at
startup. The issue called for independent provider and single-thread
verification. The metadata and declared settings are the extent of the
evidence for threading.

The recorder budget runs from meter construction through final success
encoding. Interpreter startup, imports and file I/O fall under the outer
limit. A call can overrun between checks and RSS sampling can miss a peak.
Before comparing the arms, require a complete receipt under the byte limit
and a successful host exit. A refusal preserves charges and partial
observations and suppresses aggregate accuracy, error and rate summaries
across both widths. A physical write or supervisor failure invalidates
any internal completion. Preserve any empty or partial output.

The only interfaces are `--describe` and exclusive `--output` to a fresh
path. The one output allowance ended on entry. A further attempt would
need separate admission with fresh paths and a new prospective freeze.

The [inert controls](../tests/test_dense_cue_readout.py) substitute graph
inputs, both backends and task ports. They can check the bookkeeping and
refusals. The measured agreement above applies only to the declared inputs.
Physical checkpointing, larger tiers and wider task behavior remain open
under [R9.7](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28).
