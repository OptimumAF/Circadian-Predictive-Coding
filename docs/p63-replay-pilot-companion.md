# What changed when the pilot added replay?

In this historical P6.3 development pilot, ordinary predictive coding (PC)
and neutral circadian PC gained the same amount on seeds 41 and 43 and tied
their no-replay controls on 59. Backprop tied on 41 and 43 and lost ground
on 59. The two PC variants matched bit for bit
in their final parameter hashes and metrics in both replay settings. This pilot found no benefit
specific to the circadian mechanism.

## Paired changes at width eight

Read each arrow from replay off to replay on. A and B are successive tasks.
The final mean gives equal weight to A and B after training on B. Each
change below is the published on-minus-off contrast. Signed forgetting is A
accuracy after A minus A accuracy after B. A negative value means the A
score rose during the B phase.

| Seed | Backprop final B | Backprop mean change | Both PC arms, A after A | Both PC arms, final A | Both PC arms, mean change | Both PC arms, forgetting change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 41 | .833333 → .833333 | .000000 | .833333 → .958333 | .916667 → .958333 | +.020833 | +.083333 |
| 43 | 1.000000 → 1.000000 | .000000 | .750000 → .750000 | .791667 → .833333 | +.020833 | -.041667 |
| 59 | .833333 → .750000 | -.041667 | .916667 → .916667 | .916667 → .916667 | .000000 | .000000 |

On seed 41 replay improved initial A learning for PC more than it improved
final A. On seed 43 initial A tied and final A improved. This explains why
forgetting moved in opposite directions despite the same final mean gain.
Replay left B unchanged for both PC arms. Backprop's only loss came on B,
with no change in signed forgetting on any seed.

The published mean change in final accuracy (sample SD) was
**-.013889 (.024056)** for backprop and **+.013889 (.012028)** for each PC
arm. The [complete 24 cells](p63-replay-factor-pilot-results.md) include
the mixed width-12 controls without replay. They used 49 parameters versus
33 at width eight. Those controls changed capacity and compute. The paired
contrasts retain the published rounding and the spread describes only
three development seeds. These results establish no confirmatory ranking.

## What replay cost

The [fixed schedule](p63-replay-factor-pilot.md) gave each arm on each seed
12 full-batch wake updates on A and 12 on B, with 1,296 row presentations.
Every fourth wake epoch in each phase released the two newest IDs from
the shared queue. Each replay arm used the same 12 selected rows across
six boundaries, with 12 extra one-row optimizer updates. Off arms did no
replay work. Both neutral circadian arms attempted six sleep events.
The design omitted guard evaluations and rollbacks. The plan called for
684 optimizer updates per process, capped at 720 updates and 120 seconds.

PC and neutral circadian used 48 wake inference loops covering 2,592
example-iterations, plus 24 more loops with replay. Backprop used none.
The shared queue held eight labeled rows (192 array bytes) at each boundary.
Each neutral circadian model also held a separate matching buffer of eight
rows (192 array bytes). These figures exclude Python metadata and model
memory. The two audits recorded 0.507 and 0.503 seconds for whole workers.
Peak process RSS, per-arm times and event durations were unmeasured.
Replay changed optimizer work, so these comparisons cannot establish an
equal-compute advantage.

## How to check this display

The [original register](../constraints/published-run-environments-2026-10-06.publications.json)
pins the 7,029-byte results page at SHA-256
`f96796bd07a735e0130a766d19cdf7ca4d3a6d2730d7dbd18f0c3c115bd2f47c`.
The six paths cover two distinct requests, their audits and two copies of
one 65,458-byte result with SHA-256
`ecf3f868c96779507e30328f73070edfbdfce0e255dd76eb12bd3d707c3b1de5`.
Only the requests carry dependency declarations. The complete original
environment is unknown.

The [historical readback](development-log.md#L49171-L49192) records the
same result bytes from both processes and no failure sidecar. Repetition
added no independent seeds. An early feasibility call had shown the scores
before the source and adapter hashes were fixed. The public runs used the
frozen configuration. Selection used 24 outer rows for A and 12 for B.
The workers first finished A training and its outer score, then built B.
Confirmation seeds and final roles stayed sealed.

The [current route](presentation-evidence-routes.md#development-studies-and-confirmation)
lists replay as **Later**. On January 1, 2027 the [verified export](pilot-pairs.md#verified-export)
checked both replay bundles alongside the gating pair. All 24 replay rows
and both replay worker records matched the [development ledger](development-ledger-view.md).
For another authorized rendering, follow the [export checks](pilot-pairs.md#export-both-pairs)
and verify the manifest before citing the tables.
