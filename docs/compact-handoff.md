# Switch the destination layout at a sparse checkpoint

Can a compact reader continue a full-width writer's generation, and can
a full-width reader recover the compact one? The
[recorder](../scripts/run_compact_handoff.py) separates the time to advance
a state from the cost to copy, compare, capture and restore it.
[Issue #968](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/968) prepares
software only. Any observation requires separate admission.

The [original restart comparison](partition-restart-measurement.md) used
full-width owners. Partitioned ticks took longer in all six pairs. That
allowance is spent. This handoff uses a different schedule with one serial
reference per width and no repetitions.

## The first source failed to start

[The single #980 attempt](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/980#issuecomment-8278930454)
spent its allowance at `68fa300e`. DevGuard admitted 8 GiB in slot 3.
The [preflight](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/980#issuecomment-8278879255)
confirmed the 1,088-call declaration on Windows 10.0.26300 x64, CPython
3.11.0 and NumPy 2.4.6 with scipy-openblas 0.3.31.188.0. The environment
requested one math thread. The performance counter resolution was 100 ns.

Two failures independently blocked the comparison.

1. At width 300 all 64 serial ticks and 64 trace writes returned. The first
   full-to-compact `source_setup` raised `ValueError` after 203,300 ns.
   The meter charged one attempt and zero returns. The worker recorded
   the phase and exception class only.
2. The [host rule](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/980#issuecomment-8278872105)
   required exactly three cumulative job processes. The supervisor counted
   four. Launcher PID 47092 and reported worker PID 45084 were distinct.
   The receipt cannot identify the extra process. Both commands exited 1.
   The host reported zero active processes at settlement, no timeout and
   no captured console output.

The pinned source explains the setup error. The
[input tuple](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/68fa300ead97722466b44c91e387e2eee4fdf761/scripts/run_compact_handoff.py#L163-L176)
ends with `initial, drives`. The
[shared constructor call](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/68fa300ead97722466b44c91e387e2eee4fdf761/scripts/run_compact_handoff.py#L262-L270)
expands it positionally. The
[runner](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/68fa300ead97722466b44c91e387e2eee4fdf761/src/core/partitioned_recurrence.py#L52-L74)
expects `drives, initial` and checks the state first after graph validation.
The [state validator](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/68fa300ead97722466b44c91e387e2eee4fdf761/src/core/sparse_recurrence.py#L15-L22)
therefore receives the drive matrix of shape `(8, 300)` where it requires
`(300,)`. Both directions use this same call.

The worker recorded 87,802,400 ns elapsed and a peak of 35,414,016 bytes
across 272 RSS samples. Host observation took 320,487,100 ns and cleanup
took 59,600 ns. These costs cover a failed attempt. The worker verified
zero states, advanced zero partition ticks and transferred zero frames.
It never reached the reverse direction or width 3,000. The success-only
auditor did not run. Byte continuity, recovery, relative speed and scaling
remain unresolved. The protocol below records the planned work. The
allowance is spent and permits no retry.

The [corrected caller](../scripts/run_compact_handoff.py) now passes
`drives` and `initial` by name to the shared constructor. An
[inert wiring check](../tests/test_compact_handoff_wiring.py) intercepts
the first setup and binds five distinct objects to the public signature.
It stops before construction. The observed failure above belongs to the
[pinned original](https://github.com/OptimumAF/Circadian-Predictive-Coding/blob/68fa300ead97722466b44c91e387e2eee4fdf761/scripts/run_compact_handoff.py).
The correction provides no new measurement or process evidence.

The lead retained both files under `D:/Dev/_Temp/circadian-491-resume/`.
The supervisor's worker digest matched the recorded digest.

| Receipt | Bytes | SHA-256 |
| --- | ---: | --- |
| `handoff-968.json` | 3,668 | `c676fb5609dc669244f3f228c2f54a5bc5b4959904f004b156b51630448f4bbb` |
| `handoff-968-host.json` | 1,255 | `064353177e4b11d68154e4bde4ab28d76a5f093f25711e408c604830a9e7af86` |

## One trace and two directions per width

Use the CPU float64 ring specified in the [earlier recorder](../scripts/run_partition_restart.py).
For every destination j in order, take sources `(j + offset) mod N` with
offsets 0, 1, 7, 19 and respective weights 0.40, -0.15, 0.08, 0.05. Floor
cuts give three contiguous owners. Count crossings separately by inverting
the floor cuts when enumerating the edges. Each width restarts NumPy's
default generator with seed 28. Draw N initial values uniformly from
[-0.2, 0.2), then eight drive rows from [-0.1, 0.1). The input SHA-256
covers the two int64 endpoint arrays in source then destination order,
float64 weights, initial state and drives as native C-order bytes.

Process 300 then 3,000 units. At each width start with the
[serial reference](../src/core/sparse_recurrence.py). Tick t starts at zero
and writes row t of a 64-row trace with
`tanh(project(previous) + drives[t % 8])`. Freeze the trace and retain its
SHA-256. Construct a new [runner](partitioned-recurrence.md) for each role
in the following fixed order.

| Direction | Original runner | Replacement | Resume drive row | Final next tick |
| --- | --- | --- | ---: | ---: |
| Full to compact | Full for 29 ticks | Compact for 35 ticks | 5 | 64 |
| Compact to full | Compact for 29 ticks | Full for 35 ticks | 5 | 64 |

1. Check the original at tick zero. After every update read a detached state,
   check next tick, shape, type and finiteness, then compare all 64 bits per
   position to the matching reference row, including signed zeros. On a finite
   mismatch preserve the tick, first differing index and hexadecimal values.
   Stop on the first failure.
2. At next tick 29, keep the old runner idle and select a trusted checkpoint.
   Record the plan and generation digest. The
   [version 1 codec](../src/adapters/partition_checkpoint_codec.py) takes a
   fresh checkpoint when encoding. Keep the first direction's frame until
   the second capture. Require byte-identical frames and equal plan, tick
   and digest before constructing the second receiver.
3. Build a fresh receiver with the opposite layout. Check its initial state,
   tick zero and independently derived plan. Its plan and the separately
   selected original tick and digest bind the restore. Never derive an
   expectation from an incoming header.
4. Compare the installed state to serial row 28. Require a new checkpoint to
   equal the selected one down to the shard bytes. Resume at drive index 5
   for 35 more updates. Recheck the quiescent original generation at tick 29
   after the replacement reaches tick 64. Never advance the fallback.
5. Hash each direction's 64 detached successors in order. Require equality
   with the shared serial digest. The two initial reads and one installed-state
   read bring each direction to 67 comparisons. Those extra reads stay out of
   the trajectory digest. The receipt does not retain the raw states or frames.
   A reader can check the recorded agreements and charges but cannot reproduce
   the state comparisons from their hashes alone.

## Fixed work ledger

Incoming plan bytes and the body digest protect different boundaries.
The plan hashes the original directed graph with width, owner count, edge
count, drive length, drive cycle and initial state under the versioned plan
tag. It preserves original edge order. The generation digest covers this
plan, the next tick and the ordered owner shards. The frame and trajectory
digests bind the complete encoded bytes and the 64 emitted states respectively.
A matching digest establishes neither peer identity nor freshness.

| Timed calls | Per width | Overall |
| --- | ---: | ---: |
| Inputs, serial construction and trace allocation | 3 | 6 |
| Serial updates | 64 | 128 |
| Serial trace writes | 64 | 128 |
| Direct byte comparison of frames | 1 | 2 |
| Partition constructions | 4 | 8 |
| Partition updates | 128 | 256 |
| Detached state reads | 134 | 268 |
| Separate state comparisons | 134 | 268 |
| Explicit checkpoint captures | 8 | 16 |
| Fresh capture and encode | 2 | 4 |
| Bound restores | 2 | 4 |
| **Total** | **544** | **1,088** |

Each width has 132 shared calls and two directions of 206 calls each.
The four explicit captures per direction select the original, derive the
fresh plan, verify the installation and check the fallback. Four encodes
add four internal captures, so completion requires 20 captures in all.

The meter checks time and RSS at operation boundaries. It charges an
attempt before entry and records raw nanoseconds even when a call throws. A call
that returns keeps its return count and payload charge even if the next
guard refuses it. Each phase retains its first duration, samples in order,
total and zero count. A zero is unresolved. Negative deltas or nonpositive
aggregate tick time for any leg invalidate the comparison. The shared tier
subtotal excludes arms. Each tier's timing summary includes both arms.

Serial projection entry and return are counted inside each serial tick.
An owner update exposes success or failure for the entire tick. All three
owners have links here. Reserve three owner projections for each attempted
update and confirm three only on return. Apply the same rule to output
slots. A failed update can consume part of its reservation. A complete
receipt accounts for 768 logical owner projections across all four arms.

### Which clock covers which cost?

| Phase | Timed operation |
| --- | --- |
| `inputs` | Ring, drives, totals check and input digest |
| `serial_setup`, `trace_setup` | Serial graph and trace allocation separately |
| `serial_tick`, `serial_trace` | Projection, drive, activation and finite check, then a separate detached row copy |
| `source_setup`, `target_setup` | Graph validation, layout construction, plan hash, state and drive ownership |
| `before_tick`, `after_tick` | Each complete runner update through commit |
| `*_read`, `*_compare` | Detached state copy, then a separate phase, finite and byte check |
| `source_checkpoint`, `capture_encode` | Trusted capture and separate fresh capture with framing |
| `frame_compare` | One direct bilateral byte comparison per width |
| `target_checkpoint`, `restore` | Cold plan selection, then frame and state verification with installation |
| `restored_checkpoint`, `fallback_checkpoint` | Captures for installed and quiescent generation checks |

Tick rates divide the tick count by just the corresponding tick seconds.
Use 64 ticks for the serial oracle and 29 or 35 for the legs. Each layout
also handles 64 ticks per width across opposite directions. Sum its source
and target tick nanoseconds before dividing. The trace copy and state read
phases stay separate. Save time sums the trusted capture and capture with
encoding. Cold restart sums receiver setup, the cold checkpoint and restore.
Retain restore alone. Diagnostic comparisons, subsequent generation checks,
trace hashing, bookkeeping and sampling lie outside these save and restart
sums.

The two directions cover different drive phases in the source and target
roles. Their order never changes. Keep first calls visible. One shared
process with fixed ordering cannot separate initial library work, caches and
backend costs. Restoration uses memory after startup. This protocol cannot
establish storage durability or crash recovery.

## Payloads, trace work and scratch

The table prices retained arrays and logical writes for three sequential
owners at width N. All ranges have incoming links and each receives
4N/3 edges. Both layouts use the same gathered old-state values per owner.

| Quantity | 300 units | 3,000 units |
| --- | ---: | ---: |
| Directed edges per ring | 1,200 | 12,000 |
| Shared inputs before copies, 168N bytes | 50,400 | 504,000 |
| Graph per runner, 24 bytes per link | 28,800 | 288,000 |
| Drive cycle per runner, 64N bytes | 19,200 | 192,000 |
| One state, 8N bytes | 2,400 | 24,000 |
| Serial trace, 512N bytes | 153,600 | 1,536,000 |
| Detached reads per direction, 536N bytes | 160,800 | 1,608,000 |
| Full owner outputs summed per tick, slots | 900 | 9,000 |
| Compact owner outputs summed per tick, slots | 300 | 3,000 |
| Full to compact slots over 64 ticks | 36,600 | 366,000 |
| Compact to full slots over 64 ticks | 40,200 | 402,000 |
| Logical checkpoint, 108 + 8N bytes | 2,508 | 24,108 |
| Encoded checkpoint, 118 + 8N bytes | 2,518 | 24,118 |

The full path emits three N-wide projections and takes one slice from each.
The [compact plan](compact-destination-projection.md) emits three reductions
of width N/3 and fills one N-wide candidate. Each reducer slot is eight bytes.
The compact plan can reuse its assembled vector for activation. Both plans
still need temporary gather and product arrays for up to 4N/3 links per
owner on this ring. Smaller local outputs alone cannot establish a lower
process peak.

Each crossing edge represents one eight-byte source value per tick. The
81 crossings cost 41,472 logical bytes per direction over 64 ticks. Owners
share a process and send zero network messages. Each checkpoint includes
three 12-byte owner headers, state, tick and two digests. Keeping a previous
generation adds a second logical payload. Frames, checkpoint objects,
restore slices and the receiver candidate can coexist. The first frame
stays live for direct comparison. State and trace copies, temporary setup
graphs, stable sort, masks, Python metadata and allocator overhead all
contribute to process memory. Output slots summed over time describe traffic
volume. They do not give peak resident memory.

## Future admission and refusals

This [preparation](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/968)
has zero runtime allowance. The mutually exclusive `--describe` declaration
would emit only the fixed protocol, schedule, caps and limits. It constructs
no graph or sampler and loads no numerical dependencies. Even this declaration needs
separate admission. Measurement uses `--output` and one new absolute D:
path. The future worker uses `-B -E -s -m scripts.run_compact_handoff`
from the frozen root. Direct worker scratch and caches to D: before entry.
The exclusive writer refuses an existing file. An admitted supervisor
would reserve three independent fresh destinations, `handoff-968.json`,
`handoff-968-host.json` and `handoff-968-audit.json`. Any refusal spends
the single opportunity. Keep empty and partial files.

A later child must pin the clean source, worker and dependencies, host,
wrapper, interpreter, independent receipt reader, command and fresh paths.
Use a frozen little-endian Windows AMD64 host with CPython 3.11.0,
NumPy 2.4.6 and one math thread. Set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and
`MKL_NUM_THREADS` to one before interpreter startup. The worker checks
their declarations. A future admission must separately bind the math
provider and verify actual thread settings.

| Boundary | Prospective ceiling |
| --- | ---: |
| DevGuard reservation | 8 GiB |
| Host observation and separate cleanup | 45 s and 2 s |
| Cooperative worker | 30 s |
| Absolute sampled process RSS | 256 MiB |
| Exclusive UTF-8 JSON | 256 KiB |
| Supervisor receipt and arithmetic receipt | 64 KiB each |

The monotonic Windows performance counter must be nonadjustable and report
100 ns resolution. RSS uses a nominal 5 ms interval plus explicit boundary
samples. The two samples per call, seven boundary observations including
sampler entry and exit, and any periodic observations give at least 2,183
samples on completion. An in-flight call can overrun and sampling can miss
a transient peak. Both widths share the sampled process peak.

The cooperative clock starts at meter construction after initial imports
and extends through final success encoding. The receipt timestamp is the
last explicit guard before that final encoding. A separate final clock
check follows it. Interpreter startup, output I/O and process exit need
outer supervision. Only a worker and host success with no active processes,
externally verified exit, byte count and digest, intact limits, all paired
states and frames, positive tick sums and an accepted independent receipt
can support a comparison. A caught error keeps partial counts and costs,
marks the attempt incomplete and drops the comparative timing summary.
An oversized refusal drops raw samples while preserving first samples,
totals and charges. Preserve even an empty output if the second encoding
cannot fit. A partial or failed physical write voids any comparison.

Both current ceilings stay at 3,000 units and 12,000 directed edges.
The [larger-tier resource design](sparse-recurrence-resources.md) is a
separate arithmetic projection. The fixed handoff cannot establish
parallel speedup, a learning result, numerical scaling or admission for
a 30,000-unit graph. The [R9.7 tracker](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28)
retains those decisions.
