# Why signed forgetting fell in the P6.3 gating pilot

**Historical development results.** On all three seeds, chemical gating
lowered accuracy on task A immediately after learning A. Once training on B
finished, both arms scored identically on each task. The lower starting
score accounts for the entire change in signed forgetting.

## What changed on each seed?

Read each pair from neutral to gated. The two arms shared the same scores
after B, so those columns show each value once. The original pilot measured
accuracy on 24 outer-selection rows for A and 12 for B.

| Seed | A after A (neutral → gated) | A after B | B after B | Final mean | Signed forgetting (neutral → gated) | Gated minimum plasticity |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 41 | 0.833333 → 0.750000 | 0.916667 | 0.833333 | 0.875000 | -0.083333 → -0.166667 | 0.767757 |
| 43 | 0.750000 → 0.708333 | 0.791667 | 1.000000 | 0.895833 | -0.041667 → -0.083333 | 0.809348 |
| 59 | 0.916667 → 0.875000 | 0.916667 | 0.833333 | 0.875000 | 0.000000 → -0.041667 | 0.742955 |

Signed forgetting subtracts A after B from A after A. On seed 41 the gated
arm started at 0.750000 and the neutral arm at 0.833333. Both reached
0.916667 on A after training on B. The gated arm had more ground to gain.
The original report gives a mean paired change of **−0.055556** in signed
forgetting and **zero** in final mean accuracy, which averages the two
scores after B. Each displayed value retains the original rounding.

## What the pilot measured

The [predeclared protocol](p63-gating-pilot.md) changed only the wake
plasticity floor from 1.0 to 0.2. Gating was active on every seed. The
ordinary PC and neutral circadian arms remained byte-identical after each
update, so their shared scores supply one comparison per seed.

Each arm on each seed received 12 wake updates on A followed by 12 on B,
1,296 row presentations, 48 latent iterations and 2,592 example-inference
iterations. Width stayed at eight with 33 parameters. Sleep attempts and
replay updates were zero. The [process record](development-log.md#L49065-L49077)
reports about 0.355 and 0.349 seconds for worker plus audit across the two
executions and no failure sidecar. Peak memory remains unknown.

The small outer roles give coarse accuracy steps. The repeat checked byte
agreement on the same three development seeds. Confirmation seeds and final
roles stayed sealed. These ties leave any broader retention advantage open.

## How to check the historical display

This table transcribes the [published results](p63-gating-pilot-results.md)
at `28b0e72e`. The [publication register](../constraints/published-run-environments-2026-10-06.publications.json)
binds that page to 4,037 bytes with SHA-256
`570f33bb9807910e780d7c5427aa46be8f0918d9a08f6bc0480beed2ae455beb`.

The six registered paths cover two requests, two audits and two copies of
the same 15,918-byte result with SHA-256
`ede5ebcd618c663c6cc34a142f81ea6fef8ead627069edc0019ac8e5dda516f7`.
The requests have separate timestamps and each audit binds its own request.
The register gives zero saved environment fields for each result. The
original execution environment remains incomplete.

The [family](presentation-evidence-routes.md) stays under Review. Regeneration
still requires checking both original result bodies against their registered
identities, tracing each request and audit to its roles and work, and
validating the exact inputs under a declared rendering budget.
