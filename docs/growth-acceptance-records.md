# Which records close the P6.3 growth-control check?

The [original decision](p63-parent-control-acceptance.md) accepted the
implementation of the parent-selection control. It lists five files.
The [closing record](development-log.md#L55982-L56046) accounts for
document changes and the handoff. Together they explain all nine paths
in the `p63-parent-acceptance` family of the [register](published-experiment-register.md).

## Read the two operations separately

1. Entry reconciliation established the starting point. The focused
   check recorded 152 passes and zero skips in 35.1824169 seconds. The
   source freeze took 48.3907928 seconds. Neither time measures training.
2. The original acceptance audit took 107.5824730 worker seconds and
   107.8431105 parent seconds under the 180-second limit. The supervisor
   includes the child. Adding their durations would count work twice.
3. The document record covers the changes following that decision.
   Handoff validation subsequently took 100.5649506 worker seconds and
   100.7087398 parent seconds under a separate 180-second limit. It checked
   source, input and proof preservation. The closing log records the C9
   status change among 355 task lines and preservation of 240 plan rows.
4. The handoff used a snapshot of the log before the outcome was appended.
   The final append connects that prefix to the outcome and parent
   operation. The snapshot itself sits outside these nine paths.
   A later copy of the live log cannot stand in for that snapshot.

## Checked identities

The [January 1, 2027 check](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1084)
matched every file below to the registered byte count and SHA-256,
634,694 bytes in total. Paths are relative to `artifacts/runs/`.
The check read each file once as bytes. The explanations above come from
the original tracked records. No saved operation was repeated.

| Role | File | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| Document changes | `c9-document-change.json` | 5,081 | `69dffff076e4d456b5438aac08f458aa2f2cc1f7db8490a9e6f6925be656d0f2` |
| Entry reconciliation | `c9-entry-reconciliation.json` | 75,680 | `a5844841b560dd2c5d0df723301885550ba0a32b854d3bbed749ac5169622e06` |
| Focused checks | `c9-focused-correctness.json` | 58,939 | `106451e51d56c7fd19744de51b4c0c3b8b51943e7aa7d101fd1f51ba64773c3c` |
| Final log append | `c9-handoff-final-log-append.json` | 3,070 | `d4e93b51981475a1dbad9c4f174a9806e319017e98642a207fbe6df386ebb8a7` |
| Handoff supervisor | `c9-handoff-operation.json` | 826 | `86c9e0afd608b69113f173e4c0a54ee45a7a42421b47149843a027d50610af1f` |
| Handoff validation | `c9-handoff-validation.json` | 86,518 | `5a9938aa0a0c8a4660169423c95407e37c5b2637d6fe83d638149d77d994c17a` |
| Acceptance audit | `c9-original-acceptance-audit.json` | 322,749 | `60d2250ba0d528319a000032f649d869feb9d1f5e263ad25c80158e0deb85b4d` |
| Acceptance supervisor | `c9-original-acceptance-operation.json` | 1,659 | `3a21a589a3e9c5e518690ba4afe360a5fe59a6a900f03ad76c6a9c2d73ecfa99` |
| Frozen source | `c9-original-acceptance-source.json` | 80,172 | `185f98f20b54f6edc10647cb0a44817ee2743342585624203b74eb794a18547a` |

The [six original growth intervals](p63-parent-control-acceptance.md)
all contain zero. The nine records add no replications. They leave
superiority and equivalence unresolved.
Keep [development observations](development-ledger-view.md) separate
from [independent confirmation](intervals-view.md).
