# Dense and sparse costs for the same learned first move

[Issue #564](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/564) compared
two storage formats on a fixed recurrence. The
[delayed instruction comparison](partition-cue-readout.md) later fitted a head
on serial and partitioned sparse states. Both sparse arms chose the correct
first direction on four of eight public cases and solved zero of four
opposite-cue pairs at each width. The
[paired recorder](../scripts/run_dense_cue_readout.py) asks how much each
backend costs when it must also produce its own features, fit and decisions.

[Issue #924](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/924) covers software
preparation only. This document specifies a prospective comparison. The
original attempts are spent. A new measurement needs separate admission.

## What is paired?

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

## Work and memory limits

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

## Admission and failure handling

Before any future observation, freeze the exact revision, host, CPU,
Python and NumPy builds, wrapper, fresh output paths, report reader and
budgets in a new child. Independently verify the BLAS provider and one math
thread. Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to
1 before interpreter startup. The recorder checks these declarations.
Use the host admission command once, with exclusive destinations on D:,
and preserve the outer elapsed time, exit, byte counts and receipt hashes.
Allow at most one invocation with no retries, extra tiers or selection.

The cooperative 30-second budget starts at meter construction and
extends through final success encoding. Interpreter startup, import and
output I/O remain separate outer costs. Limit sampled RSS to 256 MiB at
nominal 5 ms intervals and phase boundaries. In-flight calls can overrun
and sampling can miss a peak. A refusal retains incurred work and partial
observations. It removes aggregate accuracy, error and tick-rate summaries
across both tiers. Require a complete receipt within 256 KiB and a verified
zero exit before comparing arms. Preserve an empty or partial receipt on
write failure. The exclusive writer refuses an existing destination.

The interface accepts either `--describe` for a declaration or `--output`
with one fresh report path. The latter spends the entire future allocation
on entry. A physical write or outer-wrapper failure overrides an internally
complete record. No performance or behavior comparison survives such a failure.

The [inert controls](../tests/test_dense_cue_readout.py) substitute graph
inputs, both backends and task ports. They can check the bookkeeping and
refusals. Native array execution, numerical parity, physical checkpointing,
larger tiers and wider task behavior remain separate evidence requirements
under [R9.7](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28).
