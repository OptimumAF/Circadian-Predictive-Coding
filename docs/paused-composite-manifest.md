# Bind a retained managed pause to a fresh manifest

Use [bind_paused_manifest](../src/adapters/paused_composite_manifest.py)
only for a **fresh managed generation** under an independently trusted
survivor. The helper computes three digests in memory. It neither creates
a journal nor changes an initialized manifest. Keep the owner, source gate,
graph, coordinator lane and receipts private and isolated throughout.

## Before initialization

1. Retain the original owner, lifecycle, shared runtime, gate, resource callback
   and independent sharing policy at installation. Keep source, policy, authority
   digest, component pins, limits and checkpoint identity outside candidate data.
   Establish ownership and prepay capture, hashing, encoding and failure costs
   before any work. Preserve the original session start, caps, admitted work,
   copy charges, attempts and RSS history across initialization.
2. Use [the same-lease capture](../src/app/managed_composite_capture.py)
   once. Keep that exact object as `original`, including its private references.
   The paired metadata must be the graph's own record object. Each paired port
   must be the original reference in the graph's ordered projection. The adapter
   checks gate, callback and lock identity without dereferencing the live gate.
   It compares the detached sharing fields and deferrals with the paused witness.
   Continue to exclude serving, updates, new deferrals and changes of ownership.
3. Independently pin the [coupled graph](coupled-composite-codec.md) digest
   using the original source/policy binding and capture limits reduced by
   one record plus one per recorded deferral. Supply that `capture_sha256`,
   the separately known `authority_sha256`, the original aggregate record
   and codec limits and the trusted component manifest. The lifecycle and graph
   capture allowances must agree before reduction. The adapter re-encodes the
   graph and gives the remaining encoded bytes to the [paired envelope](managed-paused-checkpoint-codec.md).
   Both encodings reuse the same observation. Independently accounting for the
   graph digest requires an additional encoding or a trusted prior producer.
4. Retain the returned manifest separately from all proposed bytes. Use only
   that manifest in the original, independently constructed initialization
   record. A new generation cannot be used to refresh any existing session.

| Managed field | Digest covers |
| --- | --- |
| `payload_sha256` | Complete canonical coupled graph with the reduced bounds, verified against the original producer pin |
| `lifecycle_sha256` | Complete paired envelope including its header, graph binding, sharing and managed records |
| `sharing_sha256` | Canonical 144-byte sharing component for [paused gate preparation](paused-gate-recovery.md) |

The surviving caller remains responsible for the native, inbox, consolidation
and actor component pins. The adapter carries these four through from the trusted
template and checks source and policy equality. It rejects equality between
payload and native digests. Never use this mapping with native-only completion.
The typed inputs form a local provenance contract. They cannot authenticate
a caller, establish a capture lease retrospectively or detect a jointly replaced
original and expectation.

## After initialization

Under exclusive external ownership, call `acknowledge_paused_manifest` with
the original coordinator, independent sequence-zero record, bound manifest,
same independently retained codec limits and independently acknowledged first
report. The exact current coordinator record must agree. Only sequence one,
monotone observed time and RSS high water may differ from the initial record.
Stopped, uncertain, expired, busy-attempt, closed or failed cases refuse.
The helper returns the supplied receipt for the `acknowledged` argument of
[prepare_paused_gate](../src/app/paused_gate_recovery.py). That later operation
still checks the journal, process facts and resource identity under its own
paid protocol. A subsequent report or reservation supersedes this first receipt.

Reserve at least one checkpoint attempt and the combined encoded byte ceiling
plus 144 logical bytes for the separate gate encoding before binding. Receipt
validation checks that minimum against cumulative spent work. Only the caller's
independent ledger can establish attribution, charge earlier copies, avoid
reuse and preserve failed charges. Include all source copy costs, producer
encoding, intermediate codec allocations, hashing scratch, elapsed time and
peak RSS separately. The existing handoff and preparation consume additional
attempts and bytes. If any independent pin, charge, agreement or surviving
reference is missing, keep the state offline.

This boundary returns metadata only. The survivor must still prevent races,
retain original receipts, prove worker loss, recheck gate drift and discard
obsolete staged results. It grants no publication, training, replay, installation,
replacement ownership, crash qualification or retry.
