# What would it cost to preserve a sparse recurrence at scale?

The [first two measured tiers](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/564#issuecomment-7396207315)
used four incoming weights per unit. At that degree the edge arrays cost 96 bytes
per unit. Keeping 100 complete state vectors adds 800 bytes per unit. History
alone can therefore cost more than the wiring. Changing the degree to 1,000
reverses that balance.

This design uses abstract computational units. The 86 billion example in
[the roadmap, §8.3](../RESEARCH_ROADMAP.md#83-scaling-arithmetic--explicit-illustrative-assumptions)
is a sensitivity check. An abstract unit count supplies no evidence of a human brain,
anatomical fidelity, intelligence or consciousness.

## What a larger implementation must preserve

The [reference](../scripts/run_sparse_recurrence_demo.py) evolves a synchronous
state on a directed ring. For destination `j`, take sources `(j + offset) mod N`
at offsets 0, 1, 7 and 19, in order, with weights 0.40, −0.15, 0.08 and 0.05.
At tick `t`, sum their weighted old values, add drive `d[t mod 8, j]`, then
apply `tanh`. Every destination reads the same tick before any successor
becomes visible. The original seed is 28. Preserve the exact start and eight
drive arrays for a paired comparison.

Keep finite float64 inputs, products and states, identical edge order at
each destination, the same reset boundary and fixed weights. Reject duplicate
edges and nonfinite updates. Compare every state with the original small-tier
reference at its declared absolute and relative tolerances of `1e-12`. Changed
summation order, reduced precision, skipped messages, asynchronous reads or
pruning require new equivalence evidence. The base model learns nothing during
a trajectory. Scaling this rule preserves its fixed projection and state
evolution. The [delayed-cue circuit](sensorimotor-reference.md) separately fits a
motor readout from TRAIN examples and freezes it before development. Preserving
that behavior would also require matched inputs, reset points and the same
12 TRAIN labels, ridge penalty 0.01, unpenalized bias and frozen evaluation.
Compare the fitted coefficients, motor scores, decisions and real task outcomes
with the single-worker reference. Stop on a change to any decision even if the
scores remain close. Its motion feedback and fitted head are outside this projection.

## Count the bytes

Run the [arithmetic estimator](../scripts/estimate_sparse_recurrence_resources.py)
from a checkout. It prints a JSON object using Python integers and allocates
no arrays of the requested size.

```powershell
python -m scripts.estimate_sparse_recurrence_resources --units 3000 --fan-in 4 --history 100
python -m scripts.estimate_sparse_recurrence_resources --units 86000000000 --fan-in 4 --history 100 --remote-edges 258000000000
python -m scripts.estimate_sparse_recurrence_resources --units 86000000000 --fan-in 1000 --history 100 --remote-edges 8600000000000 --eligibility
```

Assume `N` units, `K` distinct incoming sources per unit, `E = N × K` directed
edges, `H` retained diagnostic ticks and `R` edges crossing ownership boundaries.
Defaults are zero history and local ownership. Self-links stay local.
`L` is one with `--eligibility` and zero otherwise. Each scalar and each signed
endpoint index occupies eight bytes. These are logical payloads in bytes.

| Payload | Bytes | Reason |
|---|---:|---|
| Weights | 8E | One float64 value per directed link |
| Sparse indices | 16E | One int64 source and one int64 destination |
| Current and next activation | 16N | Two vectors across the update barrier |
| Drive cycle | 64N | Eight full vectors |
| Product buffer | 8E | One weighted value per edge |
| Diagnostic history | 8HN | Successive post-update states |
| Optional eligibility | 8LE | One hypothetical persistent scalar per edge |
| Working arrays | (32 + 8L)E + (80 + 8H)N | Sum of the preceding rows |
| Dense comparison | 8N² | Matrix alone, excluded from the sparse sum |
| Remote traffic per tick | 8R | One float64 value per crossing, counted once |
| One standalone checkpoint | (24 + 8L)E + 72N + 8 | Graph, eligibility, drives, current state and uint64 tick |

The estimator reserves space for the full product vector because the
[current projection](../src/core/sparse_recurrence.py) forms weighted edge
values. A streaming reducer could avoid that vector if it preserves ordering.
Conversely, gathers, validation, auxiliary source copies, serialization,
network queues, allocator overhead, runtime and OS memory all cost extra.
Working bytes describe selected arrays. Host admission needs a measured peak
with headroom for those additional allocations.

### Check against the measured tiers

At 300 and 3,000 units, the recorded sparse/dense matrix payloads were
28,800 / 720,000 and 288,000 / 72,000,000 bytes, respectively. At 3,000 units
the 216,000-byte start plus drives equal nine vectors. The paired 100-tick
traces occupy 4,800,000 bytes and one product vector occupies 96,000 bytes.
The estimator's single sparse worker keeps just one trajectory, for 3,024,000
working bytes. The original paired process also held dense arrays and other
objects and reached 119,828,480 bytes sampled RSS. The
[arithmetic tests](../tests/test_sparse_recurrence_resources.py) check those
published array counts without repeating the qualification.

### Two illustrative projections

Both examples use 86,000,000,000 units and 100 history ticks. Decimal TB means
10¹² bytes. The table rounds checkpoint figures to three decimal places.

| Assumption | Four-link ring | 1,000-link sensitivity case |
|---|---:|---:|
| Directed edges | 344 billion | 86 trillion |
| Weights and indices together | 8.256 TB | 2,064 TB |
| History | 68.8 TB | 68.8 TB |
| Eligibility | 0 TB | 688 TB |
| Working arrays | 86.688 TB | 3,515.68 TB |
| Remote payload per tick | 2.064 TB | 68.8 TB |
| Two rotating checkpoints | 28.896 TB | 5,516.384 TB |

The first cut assumes all three non-self links per unit cross partitions.
The second assumes 10% of the directed edges cross. Fan-in 1,000 changes
connectivity and only prices a hypothetical graph. Roadmap §8.3 used a
two-byte weight and an illustrative 16-byte aggregate per connection, giving
172 TB and 1.376 PB. Here a single float64 weight and two endpoint indices
already cost 24 bytes. The 688 TB trace allowance buys one scalar per edge.
A candidate rule would still need to define the trace decay, local signal,
training boundary, update ordering and delayed feedback. Neither gradients,
optimizer moments nor replay examples are covered. A future learner would have
to preserve its independently specified updates and retained-task behavior
after restart before receiving credit for learning.

## Partition and recover

Assign each destination and its ordered incoming links to one worker. Send
old source values on a predetermined schedule and wait for the full tick.
The table assumes each remote edge sends its value once. A schedule sharing
one source value per remote owner can lower payload. Per-message IDs, headers,
retries, synchronization, routing, gradient exchange and contention add costs.
For an assumed rate of `f` ticks/s, budget `8Rf` payload bytes/s across the cut.
Actual link load depends on the busiest worker and route. The estimate supplies
no attainable tick rate.

After all workers commit a tick, pause updates and stream one checkpoint
generation. Store the ordered graph, current state, drives, optional traces
and next tick number. Rebuild temporary vectors and discard diagnostic history.
Restart from the last fully verified generation if a write, consistency check
or manifest publication fails. Bind all shards to the same tick, protocol and
graph digest and verify each shard before advancing. Refuse tick counter wrap. Keep the old generation
until the new manifest is durable. The byte budget doubles the standalone
payload for rotation and excludes headers and digests. For a checkpoint of
`C` bytes every `T` ticks the average write demand is `C × f / T` bytes/s.
A restart must read `C` bytes plus metadata.
At effective read bandwidth `B` bytes/s, payload alone needs at least `C / B` seconds.
Replaying the last interval can cost up to `T` additional ticks if every checkpoint
succeeds and the latest one remains intact. Training with replay or unrolling
would also require its exact history, RNG, optimizer, stream cursor and task
state in a recovery plan.

## Admission and research decisions

The current port caps width at 3,000 and directed edges at 12,000. It checks
duplicates by packing a pair as `source × N + destination`. At 3,037,000,500
units the largest possible key exceeds signed int64 even though each endpoint
fits. The estimator flags that boundary. A larger implementation would need
pairwise uniqueness checks without packing, independently bounded shards and
checked array lengths. At large sizes retain exact JSON integers in a reader
that supports arbitrary precision.

Before any larger tier, require a separately scoped budget for a small
partitioned replay. Check every tick against the serial baseline, inject a
checkpoint interruption and compare the resumed state and subsequent trajectory.
Measure actual bytes, peak RSS, transfer volume, checkpoint time and steps/s
before deciding whether a larger tier fits. R9.7 also requires task learning
and backend comparisons. R9.8 still needs replayable recovery, cue memory,
retention and transfer against controls. Stop escalation on a mismatch, lost
state or resource overrun. Those decisions and G9 stay with
[the R9 tracker](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28).
