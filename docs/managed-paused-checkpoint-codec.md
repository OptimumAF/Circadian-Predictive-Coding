# Paused sharing and managed record bytes

Use [ManagedPausedCheckpointCodec](../src/adapters/managed_paused_checkpoint_codec.py)
when a trusted caller already holds the result of
[capture_managed_paused_records](../src/app/managed_sharing_observation.py).
Take that observation once under the [original pause](managed-sharing-observation.md).
Encode after releasing the lease. The caller retains the original observation
and supplies the capture identity, authority digest, component policies and
source and policy digests independently. Supply the expected SHA-256 of the
entire envelope from a trusted channel on readback.

Two individually valid components may straddle a paid update or a withdrawal.
The adapter compares the canonical gate to the original counters and deferrals
and checks the complete managed observation against the same retained pair.
The wire carries the original reference layout. Decoding reuses the exact
authority tuple from that original and detaches the metadata, preserving its
internal aliases. Opaque ports stay in the process. The adapter never calls
a port, acquires a lease or reinstalls a runtime.

## Version 1

The 120-byte big-endian header starts with ASCII `CPCPAUS1`, followed by a
32-byte caller-supplied capture identity, two unsigned 64-bit byte lengths
and two 32-byte SHA-256 digests. Gate comes first in each pair. The payload
contains exactly one [144-byte gate](durable-checkpoint-codecs.md#paused-sharing-observations)
and one [canonical managed record](../src/adapters/managed_record_checkpoint_codec.py).
Both use the supplied source and policy binding. The managed record also
binds the original authority digest.

Pass the original **combined** record allowance. The gate and each present
deferral reason consume one record. The managed component receives the rest,
including its existing cursor and holder charges. The encoded byte ceiling
covers header and both components together. Only the remaining bytes after
the header and gate are available to the managed component. This is a wire
limit. Temporary allocations and memory retained by references are separate.

The [literal controls](../tests/test_managed_paused_checkpoint_codec.py)
exercise exact capacity and substitutions under recomputed hashes. A trusted
caller must keep the original witness independent of proposed bytes and
assign the capture identity to that interval. Matching values cannot prove
which process made a capture or whether it is still current. This API has
no persistence, restart, recovery or permission-transfer operation.
