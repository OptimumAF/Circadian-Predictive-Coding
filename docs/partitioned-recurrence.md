# Restart a sparse projection at a tick boundary

Use [PartitionedRecurrence](../src/core/partitioned_recurrence.py) to check
synchronous updates and recovery in one Python process. A destination owner
is a contiguous range of output positions. The owners run serially and share
one old-state vector. This makes the ordering contract testable before adding
transport or concurrent updates.

For width `N` and `P` owners, range `i` starts at `floor(i N / P)` and
ends just before `floor((i + 1) N / P)`. A mask selects the incoming links
in their supplied order, including self-links. At tick `t` each owner uses
the [same projection](../src/core/sparse_recurrence.py) of the old state.
It adds drive row `t mod D` to its own output positions and applies `tanh`.
Even a destination with no incoming link receives its drive. A failed
projection or nonfinite update leaves the previous vector and tick intact.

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

This control deliberately spends extra work to reuse the serial kernel. Every
owner validates the whole old vector and produces a full-width temporary before
taking its slice. Per tick, total projection work includes `P × N` checks and
output positions in addition to the edges. The table excludes temporary arrays,
object overhead, runtime, scheduling and physical I/O.

## Verify recovery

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
