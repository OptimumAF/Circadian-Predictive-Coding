# Restart a partitioned recurrence from bytes

The [partition codec](../src/adapters/partition_checkpoint_codec.py) captures
one [serial runner](partitioned-recurrence.md) at a complete tick boundary.
The caller keeps the original configuration and a trusted record of the
chosen generation. Serialize all calls on each runner. Keep the last verified
generation until the next one is complete.

## Capture and restore

Here `source` and `target` are separately constructed five-unit runners with
two owners and identical graph order, initial state and periodic drives.
The plan comes from the target's original configuration. The tick and
digest come from the chosen source generation before any transfer.

```python
from src.adapters.partition_checkpoint_codec import encode_partition, restore_partition

plan = target.checkpoint().plan
chosen = source.checkpoint()
frame = encode_partition(source)  # Keep source quiescent between these calls.
assert len(frame) == 146
restore_partition(
    target,
    frame,
    width=5,
    owners=2,
    expected_plan=plan,
    expected_tick=chosen.next_tick,
    expected_digest=chosen.digest,
)
assert target.checkpoint() == chosen
```

Supply the expected values independently of the incoming frame. Reusing
an old tick and digest explicitly selects rollback. The digest detects
corruption and provides no peer authentication or freshness guarantee.

## Version 1 layout

All integers are unsigned little-endian. State values are native float64.
A receiver rejects a foreign order marker. There is no byte swapping.

| Offset | Bytes | Contents |
|---:|---:|---|
| 0 | 4 | ASCII `PREC` |
| 4 | 1 | Version 1 |
| 5 | 1 | ASCII `L` for little-endian state or `B` for big-endian state |
| 6 | 2 | Width N, 1 through 3,000 |
| 8 | 2 | Owner count P, 1 through N |
| 10 | 8 | Next tick |
| 18 | 32 | Original plan digest |
| 50 | 32 | Generation digest |
| 82 | 12P + 8N | Ordered shards from the original checkpoint |

Shard i starts at byte `82 + 12i + 8 floor(iN/P)`. Each shard begins with
the next tick and a four-byte owner ID. The decoder checks the exact
immutable byte length against the caller's bounded dimensions before
examining the header. It derives offsets from those dimensions. The
[existing restore path](../src/core/partitioned_recurrence.py) verifies
the local plan, all shard boundaries and prefixes, manifest and finite
state before installing state and drive phase together.

## Byte accounting and limits

The logical checkpoint costs `72 + 12P + 8N` bytes. The frame adds ten
bytes. Five units and two owners therefore cost 136 logical bytes and
146 encoded bytes. Holding two such frames costs 292 encoded bytes.
The maximum frame size is 60,082 bytes by arithmetic alone. Call
`partition_frame_size(N, P)` before allocating an external read buffer.
The decoder receives already allocated bytes and cannot bound upstream I/O.

These counts exclude the separate graph and drives, Python objects, live
state, temporary copies, physical storage blocks and filesystem metadata.
The adapter performs no file or network writes. RSS, physical disk costs,
durability and restart throughput remain unmeasured under
[R9.7](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28).

Run `python -B -m pytest -p no:cacheprovider tests/test_partition_checkpoint_codec.py`
for the [literal controls](../tests/test_partition_checkpoint_codec.py).
They check exact continuation from the second drive row through tick four,
recovery after a truncated successor and unchanged state on refusal, including
nonfinite values in the final shard even with a matching manifest.
