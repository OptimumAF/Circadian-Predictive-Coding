# How much replay storage did an arm own?

Pick one family, one seed and **one checkpoint**. An arm owns its retained
input and target arrays. The family and seed together identify the context
that can supply a shared first-in, first-out queue (FIFO). Several arms can
draw from that queue. Count it once for the context.

## Follow one replay context

In the [replay family](p67-confirmation-scope.md), a baseline can receive
replay even though it owns zero buffer bytes. After A, look for eight shared
rows. Each row contains 16 input bytes and 8 target bytes, so this queue
contributes 192 bytes to the context. Read the owned bytes of each arm
separately. Charging all consumers for the same queue inflates storage.

The **Rows** column counts shared examples present at that boundary. The
ledger's 3,200 input and target pairs count owned entries across checkpoints.
Either count can differ from replay exposure. A single retained row can
supply many updates or none. A rejected replay can still consume optimizer work.

## Why three different states show zero

The [checkpoint ledger](p610-retention-costs.md) records three points per
arm across 560 rows. These counts cover all 1,680 checkpoints.

| State | Checkpoints | Retention view | Owned array bytes at that point |
| --- | ---: | --- | --- |
| `not_applicable` | 870 | Null | 0 because the baseline has no owned replay buffer |
| `disabled` | 210 | Null | 0 because the empty buffer has a zero limit |
| `configured_empty` | 200 | Present | 0 because the configured buffer starts empty |
| `retained` | 400 | Present | 192 for eight rows at that checkpoint |

A null view alone cannot establish a zero. The
[ownership rule](adr/ADR-0166-recover-owned-retention-from-complete-checkpoints.md)
requires the saved state to distinguish an absent buffer from disabled storage.
The public display retains this distinction while omitting private examples
and their identifying metadata.

## Compare checkpoints without adding them

| Checkpoint | Owned bytes | Shared FIFO bytes | Array bytes before copies |
| --- | ---: | ---: | ---: |
| Initial | 0 | 0 | 0 |
| After A | 38,400 | 7,680 | 46,080 |
| After B | 38,400 | 7,680 | 46,080 |

Read across a single line. Each covers all 60 distinct contexts. The initial
FIFO starts empty by protocol. For replay, schedule, combined and parent,
later FIFO counts come from the last recorded boundary of each task.
Gating and sleep have no shared FIFO. Equal byte totals after A and B can
describe different contents. Summing the stages would double count storage.
The repeat adds no new arms or independent seeds.

## What changed since the inventory?

The [earlier inventory](p610-resource-inventory.md) lacked the owned-byte
field on 300 method rows. Compare its available value with **After B** only.
The ledger resolves all 300 gaps from saved state while preserving each
earlier gap flag. For example, a missing inventory value can coexist with
zero owned bytes proved by the checkpoint. The inventory still says unknown.

Array bytes exclude checkpoint copies, Python overhead, temporary allocations
and model parameters. Whole-process resident memory has a different scope.
Per-arm peak memory, elapsed time and isolated guard durations remain unknown.

The [original audit](p610-original-acceptance-audit.md) preserves the first
outcome report's 240-second timeout. The pending claim invalidated that attempt
despite a written audit. Later operations passed under the unchanged limit.
The original P6.10 acceptance used those separate reports and left this
ledger's historical flags intact. This view supplies no new measurements,
sample access or ranking.
