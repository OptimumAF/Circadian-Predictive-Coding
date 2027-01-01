# Delayed first actions at two sparse widths

[Issue #887](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/887) recorded one CPU comparison under the
[original protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/867) for
[R9.7](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28).
The [recorder](../scripts/run_partition_cue_readout.py) takes one public
instruction, learns a linear readout of a fixed recurrence and records the
first move after a passive delay. Both widths shared the same process.

## What the first move showed

The serial and partitioned readouts agreed exactly at both widths.
**Each chose the correct first move in 4 of 8 cases.** Both moved
toward the center. Changing only the instruction changed the score in
the expected direction in every pair, but never changed the action.
Both recurrent arms matched the accuracy of the memoryless and constant
controls. The ideal one-bit control chose all eight directions correctly.

The [dense and serial sparse comparison](dense-cue-readout.md) measured
update costs at the same two widths in a separate run. Both readouts
still moved toward the center on every development case. The recorder
timed sparse updates first on each tick.

### Direction and endpoint

These counts apply **separately at each width**. Each row covers the
same eight DEV cases, with two delays at each start and opposite goals.
Endpoint counts come from the observed terminal flag and unit reward
after one move. The episode ended there only for a neighboring goal.

| Method | First moves correct | Correct left / right | Pairs with both correct | Endpoints reached | Mean signed margin at 300 / 3,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial | 4/8 | 2/4 and 2/4 | 0/4 | 0/8 | +0.028954 / +0.030926 |
| Three owners | 4/8 | 2/4 and 2/4 | 0/4 | 0/8 | +0.028954 / +0.030926 |
| Memoryless | 4/8 | 4/4 and 0/4 | 0/4 | 2/8 | 0 / 0 |
| Constant zero | 4/8 | 4/4 and 0/4 | 0/4 | 2/8 | 0 / 0 |
| Retained sign | 8/8 | 4/4 and 4/4 | 4/4 | 4/8 | +1 / +1 |

From −1 the recurrent arms moved right and from +1 they moved left.
They ended at zero in every case. All four correct moves per width
pointed toward the farther goal. Each left-only control reached −2 twice
from −1. The sign control reached all four neighboring goals. Its four
other correct moves each left two steps to go. No case continued past
the first move.

Each row below gives **both recurrent arms'** signed margins, rounded to
six decimals. Margin equals score times teacher direction (−1 or +1).
The left-goal score is the negative of its margin. The right-goal score
equals its margin. The gap is right-goal score minus left-goal score
before rounding. The final column gives the move under either cue.

| Width | Start | Delay | Margin for −2 | Margin for +2 | Score gap | Both moves |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 300 | -1 | 4 | -0.043983 | +0.146585 | +0.102602 | right |
| 300 | -1 | 6 | -0.092114 | +0.105326 | +0.013212 | right |
| 300 | 1 | 4 | +0.146585 | -0.043983 | +0.102602 | left |
| 300 | 1 | 6 | +0.105326 | -0.092114 | +0.013212 | left |
| 3,000 | -1 | 4 | -0.006365 | +0.116060 | +0.109695 | right |
| 3,000 | -1 | 6 | -0.054148 | +0.068157 | +0.014010 | right |
| 3,000 | 1 | 4 | +0.116060 | -0.006365 | +0.109695 | left |
| 3,000 | 1 | 6 | +0.068157 | -0.054148 | +0.014010 | left |

The gap was smaller at delay 6 at both starts and widths. No recurrent
score tied. For every pair at either width, the memoryless and zero
controls each produced two zero scores, two zero margins and two left
moves. The sign control produced scores −1 and +1, margins +1 and +1 and
moves left and right. Its score conversion omits any cost of retaining
that bit. The lower TRAIN error at 3,000 left every DEV decision
unchanged.

### Fit and exact pairing

The recurrent TRAIN scores for the two goals were symmetric at each
delay. The table shows the magnitude of each pair, with − for the left
goal and + for the right. Both recurrent fits agreed within each width.
The memoryless fit gave six zero scores and MSE 1 at each width. The
two fixed controls required no fit.

| Width | Delay 1 | Delay 2 | Delay 3 | TRAIN MSE | Mean DEV margin |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 300 | 1.129007 | 0.784285 | 0.485959 | 0.109137905 | 0.028953536 |
| 3,000 | 1.125170 | 0.789867 | 0.488002 | 0.107321866 | 0.030926259 |

The recorder reported **66/66 bitwise state comparisons per width**
across 14 prefixes, including 18 TRAIN and 48 DEV ticks. The two independently
fitted recurrent heads had matching coefficient digests at each width.
All six TRAIN scores matched. The eight DEV scores, actions, margins
and step outcomes also agreed exactly. The read-only audit checked the receipt
arithmetic, score and digest agreement and reported comparison counts.
Each prefix has one trace digest. A digest binds the reported trace but
cannot reconstruct its states or independently replay a tick comparison.

### Charged time

All charged calls returned. The counts apply to each width. Totals include
the first call, which is shown separately to expose startup costs. All
durations in the table are **nanoseconds**. The process ran all 300-unit
cases before any 3,000-unit case. Within each prefix, the serial arm ran first and then
the three owners ran sequentially.

| Phase | Calls | 300 total | 300 first | 3,000 total | 3,000 first |
| --- | ---: | ---: | ---: | ---: | ---: |
| graph | 1 | 12,844,400 | 12,844,400 | 195,400 | 195,400 |
| drives | 14 | 189,700 | 43,600 | 643,400 | 43,500 |
| serial setup | 14 | 8,427,300 | 7,383,000 | 14,183,900 | 1,065,300 |
| serial tick | 66 | 729,100 | 47,300 | 4,632,400 | 99,900 |
| serial trace | 66 | 25,800 | 1,500 | 436,700 | 7,800 |
| partition setup | 14 | 3,728,000 | 340,100 | 35,376,200 | 2,426,500 |
| partition tick | 66 | 1,282,500 | 31,100 | 5,081,400 | 64,000 |
| partition read | 66 | 31,800 | 1,100 | 70,100 | 1,000 |
| compare | 66 | 141,700 | 3,300 | 336,200 | 4,600 |
| memoryless features | 14 | 33,100 | 2,500 | 350,900 | 17,600 |
| serial fit | 1 | 783,900 | 783,900 | 240,600 | 240,600 |
| serial train score | 6 | 17,600 | 8,400 | 18,400 | 5,000 |
| partition fit | 1 | 73,600 | 73,600 | 102,100 | 102,100 |
| partition train score | 6 | 10,900 | 2,500 | 16,600 | 3,300 |
| memoryless fit | 1 | 52,300 | 52,300 | 224,600 | 224,600 |
| memoryless train score | 6 | 9,100 | 2,300 | 44,600 | 8,800 |
| serial development score | 8 | 31,800 | 3,500 | 148,800 | 18,700 |
| partition development score | 8 | 14,200 | 1,600 | 48,100 | 7,500 |
| memoryless development score | 8 | 11,200 | 1,300 | 41,900 | 7,000 |
| zero development score | 8 | 800 | 100 | 1,300 | 200 |
| cue bit development score | 8 | 700 | 100 | 800 | 200 |
| step | 40 | 86,100 | 8,200 | 112,900 | 7,200 |

The 488 calls per width totaled **28.5256 ms at 300** and **62.3073 ms
at 3,000**. Of the 976 calls, two cue-bit conversions registered zero
nanoseconds, one per width. All other `below_resolution` counts were zero.
The monotonic QueryPerformanceCounter clock reported 100 ns resolution.
The two unresolved observations contribute their raw zeros to the totals.

| Width | Serial ticks/s | Three-owner ticks/s | Partition / serial tick time | Serial ticks + trace | Partition ticks + read |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 300 | 90,522.56 | 51,461.99 | 1.759× | 754,900 ns | 1,314,300 ns |
| 3,000 | 14,247.47 | 12,988.55 | 1.097× | 5,069,100 ns | 5,151,500 ns |

The three-owner ticks took longer at both widths. Each rate divides 66
by that backend’s total tick time in seconds. Setup, copying, comparisons
and fitting have their own charges. At 300, the first serial setup used 7.383 ms of
8.4273 ms. The first graph call took 12.8444 ms there and 0.1954 ms at
3,000. Without a reversed order, repeated attempts or isolated processes,
these first calls cannot separate startup from width or backend effects.

### Work, memory and receipt

The two widths together completed all 56 public setups and the declared
140 graph constructions including validation. The **264 ticks** comprised
132 serial projections and 396 owner projections. All six centered fits
completed their six-row solves. Each fitted arm scored six TRAIN examples,
giving 36 TRAIN scores. Five arms × eight DEV rows × two widths produced
80 scores and 80 first steps. The paired comparisons covered 132 tick
pairs, with no missing calls.

The [payload arithmetic](#work-and-accounting) applies at both widths.
Across 14 prefixes the drive tables, partition drive copies and serial
traces each accounted for 158,400 B at 300 and 1,584,000 B at 3,000.
The serial trace charge covers those writes. The partition performed the
same volume of separately timed detached reads.
The partitions accounted for 42,768 logical crossing bytes per width,
85,536 B together, and zero network bytes.

The sampler recorded 1,966 observations including boundary checks and
nominal 5 ms samples. Process RSS started at 29,274,112 B and peaked at a
sampled 36,438,016 B. That peak covers both widths together. It cannot
identify the cost of one arm or bound unsampled allocations.

The sole invocation completed on Windows 10.0.26300 x64, CPython
3.11.0 and NumPy 2.4.6. The receipt confirmed all three thread settings
were one. Both OpenBLAS exports reported one thread in the same-environment
preflight. The measured phases sum to 90.8329 ms, leaving 23.4478 ms of
the reported 114.2807 ms internal elapsed time outside those phases.
The wrapper recorded 404.4787 ms overall. The 290.1980 ms difference
covers unseparated outer costs such as process startup, imports, writing
and exit. The host and child exited 0. The single allowance is spent.

The [prospective freeze](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/887#issuecomment-8277382823)
pinned revision [be6fa800](https://github.com/OptimumAF/Circadian-Predictive-Coding/tree/be6fa80097a33d94952a135217fc5c132dd174ae).
The [original protocol](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/be6fa80097a33d94952a135217fc5c132dd174ae/docs/partition-cue-readout.md)
specified the procedure before the attempt. The two exclusive local
files are in `D:/Dev/_Temp/circadian-491-resume/`. The JSON used 33,792 of
262,144 allowed bytes. The companion host receipt is separate.

| Local file | Bytes | SHA-256 |
| --- | ---: | --- |
| `cue-887.json` | 33,792 | `5729ef13a4d272b0a724ec96ba8a439a0a628f2781d66634bb2be7e474f10ca5` |
| `cue-887-host.json` | 153 | `cbba0563f2f9b2e441ecd37ad17200f53315ade1621d4a067dc605c53fcd6116` |

This single public split demonstrates paired software execution. Neither
width beat the two zero-score controls on direction accuracy. The fixed
encoder, shared examples, one seed and fixed run order provide no basis
for extrapolating to new tasks or hardware. Dense comparisons, larger
widths, reusable state and full navigation remain separate questions.

## Protocol and inert controls

To check the protocol and its inert controls

```powershell
python -B -m scripts.run_partition_cue_readout --describe
python -B -m pytest -p no:cacheprovider tests/test_partition_cue_readout.py
```

The description allocates no graph and opens no output. The [controls](../tests/test_partition_cue_readout.py)
use five dummy lanes, scripted states, a fake solver, a fake stepper,
scripted RSS and a fixed clock.
The [restart observation](partition-restart-measurement.md)
remains a separate workload.

## One instruction and one delayed move

Each row below is a Cartesian product in the listed order. Goal changes
fastest. For example, a start of −1 and delay 4 occurs twice, once for
each direction. The two development prefixes in a pair differ only at
tick zero.

| Split | Starts | Delays | Goals | Rows | Ticks per backend per width |
| --- | --- | --- | --- | ---: | ---: |
| TRAIN | 0 | 1, 2, 3 | −2, +2 | 6 | 2 × (2 + 3 + 4) = 18 |
| Development | −1, +1 | 4, 6 | −2, +2 | 8 | 4 × (5 + 7) = 48 |

Use the [public fields](sensorimotor-reference.md) and a zero state at
every reset. At tick zero, expose normalized position, the signed public
instruction and zero displacement. For each subsequent tick the agent
stays still. Only the normalized current position remains. Cue and
displacement are exactly zero. Encode the two non-motion fields by summing
their individual tanh values times two fixed sign vectors. At each width,
draw a float64 2 by N matrix via NumPy
`default_rng(28).choice([-1., 1.], size=(2, N))`.
Both backends share that matrix. The score receives only the final
state. The environment's second observation field, action results, split,
goal and delay are absent from its inputs.

Consume exactly 1 + delay drive rows, at most seven, once each. This
matters because the [partition API](partitioned-recurrence.md) otherwise
cycles drives. The decision comes after consuming the last row. Action 1
(right) requires a finite, strictly positive score. Both signs of zero
and negative scores choose action 0 (left). Both actions are legal from
each development start. Construct a fresh [line](../src/core/line_navigation.py)
for each predicted development move. Check the actual first displacement,
reward and terminal flag. A correct first move from the opposite side
does not reach the endpoint. Accuracy uses action agreement with the
shortest-path direction. Also preserve margins, both-correct counts for
the four matched cue pairs and all scores including ties and misses.

## Compare execution and learn only the readout

Widths are 300 then 3,000. For destination j use sources
`(j + offset) % N` in offset order 0, 1, 7, 19 with weights
0.40, −0.15, 0.08, 0.05. The serial
[projection](../src/core/sparse_recurrence.py) applies
`tanh(project(previous) + drive)` and writes the trace separately. The
[three-owner runner](../src/core/partitioned_recurrence.py) advances from
its own initial zero vector, using its own copy of the drive table. It
returns a detached state after each tick. Require the ordinal and all
finite float64 bits to match the reference at each tick, including the
sign of zero. The serial arm goes first for each case. The partitioned
arm always uses three destination slices. An unavailable backend or
mismatch ends the attempt. A matching arm never supplies the other
arm's features or coefficients.

Read six terminal TRAIN feature rows, scaled by 1/√N, for each of the
three learned arms. Labels are the first teacher directions −1, +1,
repeated three times. No teacher motion is performed. For feature matrix
X and targets y, center both using TRAIN means only. With Z = X − mean(X),
solve (Z Zᵀ + 0.01 I) α = y − mean(y). Recover w = Zᵀ α and free
intercept b = mean(y) − mean(X) w. Freeze each head and retain its byte
digest, six TRAIN scores and mean squared error. Score a development state
h as (h / √N) w + b. Exact recurrent head and score equality is required
for each width. The receipt carries input, drive and trace digests for
binding the paired observations. It does not store trajectories or a
reusable checkpoint.

The memoryless comparison fits that same head on tanh of the final drive
alone. Its paired scores must coincide. It and the constant zero score
each yield four correct directions among eight balanced cases. The
`cue_bit` control assumes perfect retention of the **original public sign**
from tick zero. This one-bit oracle must get all eight directions. Its
score timing covers only converting that sign to float. The harness
charges no modeled latch writes, storage or maintenance.

The split is a public synthetic first-decision probe. It leaves open
full trajectories, general navigation, intervention recovery, task
retention, recurrence training, organism fidelity or scientific scaling.

## Work and accounting

Per width the schedule contains 14 fresh serial and 14 fresh partition
setups. Each arm advances 66 ticks. All 56 public setup calls together
construct 28 serial graphs and 28 partition runners. Each partition setup
creates one temporary whole-graph validator plus three private owner
graphs. Including validation, there are 28 + 28 + 84 = 140 sparse graph
constructions. Their costs stay inside the corresponding public setup
times. All 264 recurrent ticks require 132 serial projections plus
396 owner projections. The 14 last-row features per width bypass
recurrence. The two recurrent fits and the fitted memoryless control
per width cost **six solves total**, each with a 6 by 6 matrix. There
are 36 TRAIN predictions, 80 development predictions and 80 separate
first-step calls. The zero and cue-bit controls are included in the latter
two counts. All five decisions are fixed before any movement for that
case. The schedule includes the first call and uses one order throughout.

| Payload per width | 300 | 3,000 |
| --- | ---: | ---: |
| Directed edges | 1,200 | 12,000 |
| Graph per representation, 24 bytes per edge | 28,800 B | 288,000 B |
| Two encoder sign rows | 4,800 B | 48,000 B |
| One state or detached read | 2,400 B | 24,000 B |
| Longest drive table or serial trace | 16,800 B | 168,000 B |
| Six TRAIN vectors per learned head | 14,400 B | 144,000 B |
| One Gram matrix | 288 B | 288 B |
| Weights plus intercept per learned head | 2,408 B | 24,008 B |
| Logical crossings per partition tick | 81 | 81 |

A cut has 1 + 7 + 19 remote source values. Three cuts cost 648 logical
bytes per partition tick, or 42,768 bytes per width for all 66 advances.
This prices one float64 per cut edge. Actual network traffic is zero.
Payload sizes describe individual arrays. Caller inputs, retained copies,
temporary vectors, centered features, the six-row solve and whole-width
owner projection scratch can coexist. The source and three-owner graph
backends both perform additional checks in setup. Use the absolute sampled
RSS to account for the process as a whole.

For each phase, charge an attempt before entry, record even a failed call's
nanoseconds, then count a return before the next budget check. A failed owner
advance charges up to three possible projections. A failure after a solve
can therefore show a returned solve and an unfinished fit. The fit includes
feature scaling, centering, Gram construction, solve and recovery of w and b.
Report training and development prediction costs and first steps separately.
Tick rate divides 66 by the sum of that arm's tick seconds. Serial ticks
include state validation. The serial arm copies one full vector into its trace
per tick. The partition arm reads one full detached copy per tick and
keeps its final read for the readout. Each comparison converts both vectors to bytes
outside the tick timer. Setup includes copying the graph and, for the
partition, the drives and initial state. Separately timed trace copies
and state reads each move 66 × 8N bytes per width. These are local copies.
Accounting, feature digests and report assembly also consume elapsed
time outside measured calls. Retain first calls and report serial-first order.

The report records the host clock details, including its resolution in
seconds. Durations are raw differences in integer nanoseconds. Equal
readings mean a call was unresolved at the timer's precision. Keep
the zero, count it in that phase's `below_resolution` tally and avoid
interpreting it as instantaneous work. A negative call duration or a
nonpositive total tick duration for either backend ends the attempt.
Use these raw durations only for this sequential, in-process comparison.

The inert controls cannot exercise shape-dependent NumPy vector math or
real BLAS behavior. Exact agreement was observed only for these two
widths in this build. A split kernel can disagree even on the same host.

## Limits for the recorded comparison

The frozen comparison used its single allowance. Any further measurement
requires a separate decision and a fresh plan. The following limits were
declared before the comparison.

Require OMP, OpenBLAS and MKL thread variables listed by `--describe` set
to 1 before Python starts. The receipt checks setting equality. Backend
thread counts need independent verification. Use a 30 s cooperative wall
limit from meter creation through encoding, 256 MiB absolute sampled RSS
at boundaries and nominal 5 ms intervals, and 256 KiB maximum JSON.
Sampling may miss peaks, and a call can overrun before returning. Record
outer startup, import, output write and exit separately. A missing or
excessive observation, work overrun, parity failure or invalid value
ends the attempt. An incomplete receipt retains costs and any observed
prefix, omits throughput and returns nonzero. An exclusive open or write
failure may leave an empty or partial file. Preserve it and stop. Report
every spent attempt. Dense costs, checkpoint work and larger tiers remain
separate [R9.7 requirements](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28).
