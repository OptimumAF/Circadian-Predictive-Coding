# Measure a restart at a fixed drive phase

The [measurement harness](../scripts/run_partition_restart.py) pairs a
[serial projection](../src/core/sparse_recurrence.py) with the
[three-owner serial runner](partitioned-recurrence.md) and its
[bounded byte frame](partition-checkpoint-codec.md). It measures CPU
work and same-process restart. There are no checkpoint files, worker
processes or network transfers.

For any new measurement, a separate prospective
issue must select the exact integrated source, dependency versions, CPU
host, fresh output path, DevGuard admission, limits and one authorized
invocation before measurement. Preserve a failed attempt. The old
[#564 comparison](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/564)
used a dense arm and tolerance-based parity. Its timing and report stay separate.

## Fixed workload

The module `scripts.run_partition_restart` takes only `--output` and a
fresh report path. Importing it performs no recurrence work. The protocol
`partition_restart_first_tiers_v1` runs 300 then 3,000 units, three fresh
pairs each, with no warm-up or escalation. Every pair runs the entire
serial oracle first. Both arms use float64 and the same initial state,
directed edges in destination order and eight periodic drives.

For destination j, sources are `(j + offset) % N` for offsets 0, 1, 7 and
19 in order. Weights are 0.40, −0.15, 0.08 and 0.05. Each tier resets
NumPy `default_rng(28)`, draws N initial values uniformly in [−0.2, 0.2)
and then draws an 8 by N array uniformly in [−0.1, 0.1). Tick t applies
`tanh(project(state) + drives[t % 8])`. The input digest covers source,
destination, weights, initial state and drives in that order as native
C-order bytes. The serial trace digest covers all 100 successive vectors.

Each partition starts at tick zero and advances 53 times. Capture one
trusted checkpoint, then encode a second capture while the runner stays
quiescent. Reconstruct a fresh runner from the original inputs. Obtain
its plan from its own tick-zero checkpoint and restore with that plan,
the expected tick 53 and the trusted source digest. Verify the installed
state immediately. Resume for 47 ticks beginning at drive row 5. Each
pair requires 100 exact partition state matches plus the post-restore
match, finite values, correct ticks, layout and byte counts. Compare the
float64 bits including signed zero. Any discrepancy, even from different
vectorized math paths, stops the invocation. Never relax the check after
observing an outcome. The three repetitions must agree on plan, generation,
encoded frame and serial trajectory digests.

## Work and bytes

| Quantity | 300 units | 3,000 units |
|---|---:|---:|
| Unique directed edges | 1,200 | 12,000 |
| Cross-owner edges per tick | 81 | 81 |
| One graph, two int64 indexes and float64 weight per edge | 28,800 B | 288,000 B |
| One runner state and eight drives | 21,600 B | 216,000 B |
| Oracle trace | 240,000 B | 2,400,000 B |
| Partition comparison row | 2,400 B | 24,000 B |
| Logical checkpoint | 2,508 B | 24,108 B |
| Encoded checkpoint | 2,518 B | 24,118 B |

Each of the three cuts has 1 + 7 + 19 crossings because every owner
is wider than the largest offset. The harness enumerates the endpoints
using inverse integer cuts independently of the runner's boundary search.
It checks both partition layouts against those counts and graph storage
against the serial graph. Both the source and restart target coexist
with the serial graph and original input arrays. Account for repeated
graph and drive copies, the saved generation, frame and temporary arrays.
Logical byte counts exclude object overhead, allocator costs and RSS.

A complete invocation has 600 serial and 600 partition ticks, 600 serial
projections and 1,800 owner projections. Six pairs require six source
and six target constructions, six explicit source captures, six captures
inside encoding, six independent target captures and six restores. Each
phase records attempts, returns and elapsed nanoseconds for every call.
A failed partition tick may already have computed up to three projections.
Its unconfirmed upper bound stays separate from projections in completed
advances. No second attempt is made.

## Timing and limits

- `serial_tick`, `before_tick` and `after_tick` include the tick, checks,
  counters and trace or row write. The partition API also copies state
  on access. Cross-arm comparisons and synchronous RSS sampling occur
  outside these timings. Report steps/s as 100 divided by summed tick
  seconds per arm, excluding setup, save and restart.
- `save_ns` adds the explicit source checkpoint and capture with encoding.
  Encoding includes a fresh checkpoint. `cold_restart_ns` sums target
  construction, its plan checkpoint and validated restore. The process,
  input arrays and imports are already resident. Raw timings distinguish
  these costs from the restore call alone. This fixed order can favor the
  second arm. Three samples describe this workload and host only.
- Require `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS`
  set to `1` before starting Python. The receipt records equality checks
  for those settings. It does not inspect backend thread pools. One calling
  thread runs the recurrence with a separate RSS sampler.
- Use one cooperative 30-second budget from monitor setup through final
  report encoding. Check at operation boundaries. Imports, opening the
  destination and writing the final bytes are outside that timing.
  An in-flight call can overrun a limit. The absolute 256 MiB process
  RSS guard samples every 5 ms and explicitly at boundaries, including
  with a preliminary report held. Sampling can miss transient peaks.
- Exclusively create a single UTF-8 JSON receipt up to 256 KiB. An existing
  path refuses before work. Failures withhold the timing summary, keep
  partial charges and exit nonzero. If needed, an oversized incomplete
  report keeps totals per phase in place of raw samples. Preserve any
  empty or partial output from an I/O failure. No automatic retry.
  Physical I/O, restart after process loss, task learning, larger tiers
  and [R9.7](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28)
  scaling acceptance remain separate.

## Measured restart and continuity

All six pairs matched bit for bit at all 101 checked states, including
the restart at tick 53 and the 47 ticks that followed. **Partitioned ticks
took longer in every pair.** The median paired partition-to-serial time
ratio was 1.903 at 300 units and 1.302 at 3,000. The three repetitions at
each width used identical trajectories. Their input, plan, generation,
frame and trace digests agreed. These are timing repetitions on one host.

| Units | Edges | Cross-owner edges | Logical / frame bytes | Serial steps/s | Partition steps/s | Save μs | Restart μs | Restore only μs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 300 | 1,200 | 81 | 2,508 / 2,518 | 93,677 | 41,458 | 31.3 | 346.2 | 26.2 |
| 3,000 | 12,000 | 81 | 24,108 / 24,118 | 21,139 | 16,083 | 106.2 | 2,623.9 | 58.9 |

Rates and durations are medians. The median of paired ratios uses each
pair's own tick counts and times. Each timing below is in microseconds.
Serial covers 100 ticks. Before and after cover 53 and 47 partition ticks.
Source and target are setup calls. Checkpoints 1 and 2 read the source at tick 53 and the target at tick zero. Save combines checkpoint 1 and capture. Restart
combines target, checkpoint 2 and restore.

| Units | Pair | Serial setup | Serial | Source | Before | Checkpoint 1 | Capture | Target | Checkpoint 2 | Restore | After |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 300 | 1 | 8351.1 | 1067.5 | 367.2 | 1035.1 | 13.4 | 17.9 | 314.4 | 8.5 | 23.3 | 870.1 |
| 300 | 2 | 80.9 | 880.3 | 279.0 | 1001.4 | 9.6 | 12.9 | 273.8 | 7.9 | 26.2 | 1410.7 |
| 300 | 3 | 127.6 | 1747.5 | 458.5 | 1784.8 | 20.5 | 21.8 | 426.1 | 11.4 | 30.4 | 1540.3 |
| 3000 | 1 | 1279.9 | 8405.2 | 4003.3 | 5877.5 | 56.9 | 49.9 | 2702.9 | 43.4 | 60.0 | 2749.4 |
| 3000 | 2 | 1110.5 | 4630.9 | 2840.5 | 3327.0 | 55.9 | 47.6 | 2519.1 | 45.9 | 58.9 | 2700.4 |
| 3000 | 3 | 1107.9 | 4730.7 | 2703.8 | 3528.3 | 53.0 | 53.2 | 2516.6 | 44.8 | 57.6 | 2689.6 |

The first serial setup took 8.3511 ms at 300 units. At 3,000 units,
the first 100 serial ticks took 8.4052 ms versus 4.6309 and 4.7307 ms.
No sample was dropped. Serial ran first every time. The fixed order,
shared process and first-call variation limit timing comparisons.

The [single frozen invocation](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/829#issuecomment-8276769937)
ran on Windows with Python 3.11.0 and NumPy 2.4.6 at `f0dad741`. All
attempted phases returned. Across 1,200 ticks, there were 600 serial
projections and 1,800 owner projections. Timed calls totaled 82.2707 ms
of 135.3357 ms in the harness. The remaining 53.0650 ms includes checks
and sampling. The outer process took 364.3733 ms, including startup and
output. Absolute sampled RSS rose from 29,884,416 bytes to a peak of
38,895,616 bytes across 1,264 samples. Both process and wrapper exited
zero. The 16,710-byte JSON receipt has SHA-256
`3b80e3d6ba4daf23bf9260e97fadad1a83b5f92fd3d127fb4db0068a74031d9f`.

The timing includes trace writes. It does not isolate trace overhead or
cover physical persistence, crash recovery or parallel execution. A next
comparison should hold a task and its inputs fixed at these two sizes
and count learning and readout work separately from recurrence.

## Check the software

Run `python -B -m pytest -p no:cacheprovider tests/test_partition_restart.py`.
The [controls](../tests/test_partition_restart.py) substitute five literal
units, five ticks, a single pair, fixed clock increments and scripted RSS.
They exercise exact parity, failed phases, corrupted restore, incorrect
drive phase, late resource failures and exclusive report creation without
running either measurement tier.
