# Which result pairs feed the published views?

Nine of the eleven primary pairs match the complete input pins of an existing
view. The outcome figures and the cost index each read a different file.
Use the two source comparisons below to see what their readers checked.

Start with the [report inventory](derived-reports.md). In `paths.csv` find
the two `primary=yes` rows for an exact family. Compare the `accepted` and
`repeat` entries separately. Each pair below shares the listed byte count
**per file** and full SHA-256 in the [dated register](../constraints/published-run-environments-2026-10-06.publications.json).
Paths omit the common `artifacts/runs/` prefix. A repeat adds no independent
seed.

## Match the primary reports

### derived-matrix

- `p69-confirmation-matrix/confirmation-matrix.result.json`
- `p69-confirmation-matrix-repeat/confirmation-matrix.result.json`
- 1,973,394 bytes each. `a1e968677a7ff98ee0c8b43b3ed3945aef34547d3f7c835edccc9f564d06a086`

[Matrix](matrix-view.md) · [Source pins](../src/app/historical_matrix.py).
Keep the 560 unmeasured slots and both undefined retention ratios visible.

### derived-resources

- `p610-resource-inventory/resource-inventory.result.json`
- `p610-resource-inventory-repeat/resource-inventory.result.json`
- 15,490,091 bytes each. `46b923ad046a2c980f60a6d2d6fc16f9415c7cfe1787893c2078c2263091821f`

[Recorded resources](resources-view.md) · [Source pins](../src/app/historical_resources.py).
Separate the four process observations from the 560 arm records and 60 shared contexts.

### derived-retention-costs

- `p610-retention-costs/retention-costs.result.json`
- `p610-retention-costs-repeat/retention-costs.result.json`
- 17,804,510 bytes each. `3338c308a36425a82716e831bd276c46f6d2a2936d27afaec4930c239d04b970`

[Array ownership](retention-view.md) · [Source pins](../src/app/historical_retention.py).
Follow each checkpoint separately. The 300 gaps in the original inventory retain their nulls.

### derived-outcome-costs

- `p610-outcome-costs-v2/outcome-costs.result.json`
- `p610-outcome-costs-v2-repeat/outcome-costs.result.json`
- 39,956,601 bytes each. `5ba4d44772838113a244807b2033e8e24ef3a77ec8fe74bb967b795f7f1d4bfd`

[Outcomes and costs](historical-outcome-figures.md) · [Original acceptance](p610-outcome-cost-presentation.md).
The figure exporter reads the earlier pure body. Compare the two sizes below.

### derived-cost-join

- `p611-confirmation-costs.json`
- `p611-confirmation-costs-repeat.json`
- 112,635,395 bytes each. `214ce7ad00f61ca1aac8f85ad1381f50e9fc4235baeec59d7daf6043cc7d81dd`

[Cost lookup](cost-index.md) · [Original acceptance](p611-confirmation-cost-join.md).
The compact lookup input sits outside these five paths. Its links identify the full pair.

### derived-confirmation-report

- `p611-confirmation-report/confirmation-report.result.json`
- `p611-confirmation-report-repeat/confirmation-report.result.json`
- 7,537,678 bytes each. `363ed97dba808281d13224526b4b36614ae452188cade256992b530b6ab03088`

[Confirmation intervals](intervals-view.md) · [Source pins](../src/app/historical_intervals.py).
All 105 available simultaneous intervals include zero. Eleven statements lack bounds.

### derived-confirmation-findings

- `p612-confirmation-findings-pure/findings.result.json`
- `p612-confirmation-findings-repeat-pure/findings.result.json`
- 9,069,422 bytes each. `89de3237ac7deb6ca443d3e2f9a19038331f322ab3659763e785b4dabdecad95`

[Hypothesis crosswalk](hypothesis-crosswalk.md) · [Source pins](../src/app/historical_findings.py).
The 58 ordered pairs support 116 primary statements. All four hypotheses remain unresolved.

### derived-development-findings

- `p612-development-findings.result.json`
- `p612-development-findings-repeat.result.json`
- 43,831,409 bytes each. `1e58fc0d835af4b01558524eb6fcdf6c713a5ed830fbbcedef3bda8937172f87`

[Development ledger](development-ledger-view.md) · [Source pins](../scripts/export_development_ledger.py).
Keep the 168 outer-selection cells separate from confirmation. Gating and replay share seeds.

### derived-confirmation-activity

- `p612-confirmation-activity.result.json`
- `p612-confirmation-activity-repeat.result.json`
- 36,742,525 bytes each. `8b57d61b8728a1b83f046abddd3f9a4be4e994b600744e7f82fdde43f239a24c`

[Confirmation activity](activity-view.md) · [Source pins](../src/app/historical_activity.py).
The 3,650 decisions and 60 offers have different units. An offer alone cannot establish a commit.

### derived-pilot-variability

- `p67-pilot-variability.result.json`
- `p67-pilot-variability-repeat.result.json`
- 317,173 bytes each. `c223c8f245804d71f15f708bca0a138c217ef11047dc314ad4a7584007d1ba03`

[Pilot estimates](precision-view.md) · [Source pins](../src/app/historical_precision.py).
Each vector has three paired observations. They cannot establish a prospective seed count.

### derived-precision-feasibility

- `p67-precision-feasibility.result.json`
- `p67-precision-feasibility-repeat.result.json`
- 319,140 bytes each. `b10c760c54fb2d333715dc505ccfe4f44501766ede6c6ab4f1e2b6c73c2642fe`

[Precision constraints](precision-reading.md) · [Source pins](../src/app/historical_precision.py).
None of the 90 forecasts met the target at ten. Leave the other 26 unresolved.

## Why two views have different inputs

### Outcome figures

The [figure exporter](../scripts/export_historical_outcome_figures.py) pins
`p610-outcome-cost-pure/outcome-costs.result.json` at
39,777,631 bytes, SHA-256
`73f5892ef7d152a9a1ada89d59f877483e720026ca160a7afb146c53f4a7f4e8`.
The repeat is `p610-outcome-cost-pure-repeat/outcome-costs.result.json`.
Both count among the companion records. The exporter reads the first copy.

The [accepted v2 publication](p610-outcome-cost-presentation.md#complete-actual-evidence-and-original-parent-audit)
added provenance. Its authors checked that removing this addition reproduced
the exact pure body. The larger v2 pair carries the later reader checks.
Preserve the earlier timeout even when its result has matching bytes. Keep
stored uncertainty, absent intervals and negative observations visible.

### Joined costs

The [cost index pin](../src/app/historical_cost_input.py) names
`p611-confirmation-report-cost-input.json` at
1,608,771 bytes, SHA-256
`865112555b1323aeb873521053e51cc163b142ca82a6aa4a4d72aa08b01a3383`.
The [confirmation report](p611-confirmation-report.md) explains why this
compact input carries all 560 cost cells and points to 60 shared contexts
in both complete cost records. The index exporter checks the references
and reads only the compact input. Trace the shared proofs and supplemental
guards to the full pair. Its three recorded checkpoints per arm can miss a
temporary peak. Rejected replay still consumed work. Per-arm wall time
and peak RSS remain unknown.

## What matching bytes leave open

The 22 primary paths leave 168 companion records among the 190 registered
paths. Use the [exception guide](derived-report-exceptions.md) to retain
failed checks and earlier attempts. Repeated bytes cannot change the
acceptance status of the operation that wrote them. The [presentation
routes](presentation-evidence-routes.md) keep all eleven families Partial.
A saved dependency assertion follows its original source. Matching file
identities cannot verify a historical installation or validate the study.
