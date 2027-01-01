# Restart a sparse projection at a tick boundary

Use [PartitionedRecurrence](../src/core/partitioned_recurrence.py) to check
synchronous updates and recovery in one Python process. A destination owner
is a contiguous range of output positions. The owners run serially and share
one old-state vector. This makes the ordering contract testable before adding
transport or concurrent updates.

For width `N` and `P` owners, range `i` starts at `floor(i N / P)` and
ends just before `floor((i + 1) N / P)`. Each destination accumulates
its incoming links in their original order, including self-links.
At tick `t` each owner projects the same old vector. It adds drive row
`t mod D` to its own output positions and applies `tanh`.
Even a destination with no incoming link receives its drive. A failed
projection or nonfinite update leaves the previous vector and tick intact.

## Choose the projection layout

The default `backend="full"` keeps one [serial graph](../src/core/sparse_recurrence.py)
per owner. Each graph produces a full-width vector and the owner takes its slice.
The explicit `backend="compact"` selects one
[compact destination plan](compact-destination-projection.md) for the entire runner.
A stable sort preserves the incoming sum order. Each occupied range uses local
destination indexes with global source indexes. The plan assembles one private
vector before activation, leaving a zero projection wherever links are absent.
The runner then reuses this vector as its candidate state and applies drive and
activation over the original slices, including empty owners. Both paths validate
the entire candidate before committing the next tick.

Choose the layout at construction. `runner.backend` reports the choice.
Use `advance()`, `checkpoint()` and `restore()` as before. Reading `state`
returns a detached copy with either backend.
On compact projection overflow the finite check raises `ValueError`.
Overflow adding a drive raises `FloatingPointError` on either path.
A failed call commits no partial state, even if earlier ranges succeeded.

## Use an in-memory generation

```python
import numpy as np
from src.core.partitioned_recurrence import PartitionedRecurrence

runner = PartitionedRecurrence(
    width=2,
    sources=np.array([1, 0], dtype=np.int64),
    destinations=np.array([0, 1], dtype=np.int64),
    weights=np.array([0.5, -0.2]),
    drives=np.array([[0.0, 0.1], [0.2, -0.1]]),
    initial=np.array([0.3, 0.7]),
    owners=2,
)
runner.advance()
prior = runner.checkpoint()
runner.advance()
expected = runner.state
runner.restore(prior)
assert runner.next_tick == 1
runner.advance()
np.testing.assert_allclose(runner.state, expected, atol=1e-12, rtol=1e-12)
```

The caller supplies quiescent arrays and serializes calls. The runner copies the
graph, initial state and periodic drive cycle, and returns detached state copies.
The existing global ceilings of 3,000 units and 12,000 unique directed edges
still apply before ownership splits. Choose one through `N` owners and one
through eight finite float64 drive vectors. Tick zero consumes the first row.
Advancing past the maximum unsigned 64-bit tick raises an error.

Keep the last verified record while assembling a successor. A checkpoint binds
the protocol version, width, partition count, input edge order, endpoint IDs,
weights, original state and entire drive cycle to one plan. Each immutable byte
string includes an owner ID and the next tick, followed by that owner's state.
The receiver checks the known plan, owner order, sizes, tick, aggregate digest
and every value before installing any state. Use the same arrays and ownership
layout to reconstruct the plan on a fresh runner. A refused successor leaves
the caller free to restore the previous checkpoint and recompute lost ticks.

The digest detects accidental changes to local records. A trusted caller decides
which complete generation to use and may roll back deliberately. These records
assume identical native float64 representation and a matching local plan. Disk
writes, crash durability, freshness enforcement and peer authentication would
require a separate protocol.

The backend choice is local. A full runner and a compact runner can exchange
the same [version 1 frame](partition-checkpoint-codec.md) when they share the
same original ordered inputs and owner cuts. The plan hashes the caller's
original arrays in their supplied order. Internal storage order stays outside
the plan. A reader restores the selected state and next drive phase while
retaining its chosen backend. Supply the expected local plan and independently
selected tick and digest at the frame boundary.
Changing the input edge order or owner count still changes the plan.

## Account for each payload

| Quantity | Bytes | Five units, eight edges, three owners, three drive rows |
|---|---:|---:|
| `graph_bytes` | 24 per edge | 192 |
| Current vector | 8N | 40 |
| Drive cycle | 8DN | 120 |
| Cross-owner source values per tick | 8 × `remote_edges` | 40 for five crossings |
| `checkpoint().payload_bytes` | 72 + 12P + 8N | 148 |

The checkpoint contains two 32-byte digests, one 8-byte tick and a 12-byte
tick/owner prefix per state fragment. Retaining its predecessor doubles that
payload. The [standalone resource estimate](sparse-recurrence-resources.md)
also charges graph and drive bytes per independent snapshot. Here the caller
must retain the original configuration separately. The transfer count prices
one source scalar per crossing edge. This implementation reads shared memory
and sends zero network messages.

### Count reducer outputs and temporary arrays separately

Read `runner.owner_edge_counts` and `runner.owner_output_widths` in owner
order. These tuples include owners with zero incoming links. The first sums
to the edge count. The second prices the float64 output of each local
projection before copying or slicing. Multiply each width by eight for bytes.
An empty full owner still supplies a zero vector of width N. An empty compact
owner skips reduction entirely. Its destinations receive their drive.

For example, five units divided among three owners give ranges of lengths
1, 2 and 2. For incoming counts `(3, 0, 5)` the full outputs have widths
`(5, 5, 5)` and the compact outputs have widths `(1, 0, 2)`. This gives 120
versus 24 bytes of aggregate owner outputs per tick. A separate 40-byte
candidate vector is required in both layouts. The compact plan fills that
vector from its reductions before applying the drive.

| Logical work per tick | Full | Compact |
| --- | ---: | ---: |
| Old-state values checked | P × N | N |
| Sum of local output widths | P × N | At most N |
| Largest single owner output width | N | At most ceil(N/P) |
| Positions for drive and activation | N | N |
| Edge products across all owners | E | E |
| Candidate and detached state read, each | 8N bytes | 8N bytes |

Advancing reads live state directly in both layouts. A trace that retains
one copy per tick adds 8N bytes per tick. Gathering old states and forming
products can each need eight bytes times the busiest owner's edge count.
The width of a destination slice alone cannot bound that count. Both paths
check the global graph during setup. The compact plan also sorts links and
counts their owners. Temporary graph copies, ID maps, activation scratch,
validation masks, Python objects and the time to allocate them are outside
the edge payload. Sequential outputs can have overlapping lifetimes. Their
sum over a tick describes work volume, while process peaks need measurement.

For an empty graph the compact output widths are all zero. The assembled
vector still occupies 8N bytes, and both runners apply all N drive entries.
At the other extreme, one busy owner can receive every edge allowed by the
global limits. The compact plan limits destination output width and keeps
all its owner's products together to preserve the specified sum order.

The in-memory record and encoded frame occupy `72 + 12P + 8N`
and `82 + 12P + 8N` bytes respectively. Price a retained fallback, detached
reads, trace writes, setup, save and restore separately in a future comparison.
Keep the [published restart costs](partition-restart-measurement.md) bound
to their original full-width path. The [integration scope](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/952)
provides software and payload arithmetic only. Timing, process peak and
admission of a larger tier require a new decision.

## Verify recovery

The original suite below uses the default layout. The new controls under
[#952](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/952) cover
the compact path and mixed-layout recovery. Their execution requires separate
prospective admission.

```powershell
python -B -m pytest -q -p no:cacheprovider tests/test_partitioned_recurrence.py
```

The [controls](../tests/test_partitioned_recurrence.py) compare every tick
against a single sparse reference at absolute and relative tolerances of
`1e-12`. The restart case saves tick two, interrupts the next generation,
recovers tick two in another runner and checks through tick six. The suite
also checks order-sensitive sums, incomplete and mixed shards, incompatible
configurations and failures at the last owner. The preserved
[first-tier measurements](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/564)
cover a different serial comparison. Throughput, physical checkpoint overhead,
task learning and larger tier admission remain open on
[the R9 tracker](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28).
