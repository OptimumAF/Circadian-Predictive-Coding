# Delayed first actions at two sparse widths

[Issue #867](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/867)
defines a prospective software control for [R9.7](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28).
The [recorder](../scripts/run_partition_cue_readout.py) takes one public
instruction, learns a linear readout of a fixed recurrence and records the
first move after a passive delay. The intended CPU configuration uses
one computation thread and one process memory sampler. The partition uses
shared memory in the same process.

To check the protocol and its inert controls

```powershell
python -B -m scripts.run_partition_cue_readout --describe
python -B -m pytest -p no:cacheprovider tests/test_partition_cue_readout.py
```

The description allocates no graph and opens no output. The [controls](../tests/test_partition_cue_readout.py)
use five dummy lanes, scripted states, a fake solver, a fake stepper,
scripted RSS and a fixed clock. Neither measurement tier has run under
this protocol. The [restart observation](partition-restart-measurement.md)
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
charges no modeled latch writes, storage or maintenance. A future result
can show whether the readout approaches this simple ceiling. Preserve all
outcomes regardless of learned accuracy.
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
real BLAS behavior. The exact bit comparison still applies to a future
measurement. A split kernel can violate it even on the same host.

## Future admission

A separate child and lead approval must first pin the integrated revision
and source dependencies, Python and NumPy builds, CPU host and fresh D:
path, exact wrapper, expected settings, working directory and exit check.
The sole admitted invocation would use the script's `--output` option
through DevGuard with an exclusive new JSON path. Never substitute a
different width, command, provider or output on failure.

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
