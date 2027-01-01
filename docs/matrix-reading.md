# Read one historical confirmation matrix

Start with one family, seed and arm. The
[original two-task contract](phase6-metric-contract.md) specified three
accuracy measurements. The [confirmation protocol](p67-confirmation-scope.md)
reserved 40 final examples per task for scoring after the global freeze.
Earlier pilots used outer-selection roles. Rows mark training checkpoints
and columns identify the task scored.

| Checkpoint | Task A | Task B |
| --- | --- | --- |
| After A | Accuracy on A before B arrived | Unmeasured by design |
| After B | Accuracy on the same A examples | Accuracy on B |

The [published matrix](p69-confirmation-matrix.md) records **1,680 successful
endpoints and 560 unmeasured slots** across 560 rows. Every observed endpoint
retains correct and example counts. Zero correct is a measured result.
A failed endpoint would carry a reason, preserve other successful readings
and suppress the cell’s derived metrics. The record has no such failure.

The [scope audit](phase6-reporting-acceptance-audit.md) accepted all three
planned endpoints. The historical four-slot completion flag stays false.
The protocol specified neither a B score before B arrived nor an untrained
B reference. Forward transfer on B remains unavailable in every row.

## Read the two A scores together

- **Final mean accuracy** gives A and B equal weight after B.
- **Signed forgetting** subtracts A after B from A after A. A positive
  value means deterioration. A weak starting score leaves less room to drop.
- **Backward transfer** reverses that subtraction. A positive value means
  improvement after B. The publication recorded 241 improvements, 87
  declines and 232 ties. This descriptive reversal adds no primary test.
- **Retention** divides A after B by A after A. A ratio above one means
  improvement. At a zero starting score, leave the ratio undefined.

For example, find schedule seed **233**, arm `pc_12_no_sleep`, and parent
seed **373**, arm `pc_13_off`. Both have a measured zero for A after A.
Read the signed change from the two A scores. The ratio says “zero base”
because division is undefined. “Unmeasured” in the adjacent B slot means
the protocol omitted that observation.

## Which comparisons are supported?

The [scored protocol](p67-confirmation-scored-results.md) used ten seeds per
family. Gating and replay shared ten source IDs. The 60 family/seed groups
cover 50 distinct source seeds. Compare arms within family and seed. Repeat
files check reproducibility and add no independent seeds.

The [paired analysis](p611-confirmation-report.md) reports uncertainty for
predeclared comparisons. The [findings](p612-complete-findings.md) report
that all 105 available simultaneous primary intervals include zero. Eleven
other comparisons lacked intervals because the observed paired differences
had zero dispersion.
The four hypotheses remain unresolved in these settings. Direction counts
cannot rank models or establish equivalence.

The [resource report](p610-outcome-cost-presentation.md) separates arm work,
including rejected replay, from shared storage and sampled process memory.
Per-arm wall time, peak RSS and isolated guard durations remain unknown.
This historical display retains the original scores and limits. It provides
no new execution proof, final-role access or sample-size justification.

The [presentation inventory](presentation-evidence-routes.md#reports-derived-from-earlier-publications)
lists the comparison matrix as **Partial**. The [verified export](matrix-view.md#verified-historical-export)
preserves all 560 unmeasured slots and both undefined ratios. The
[request and audit checks](report-receipts.md#verified-report-receipts) cover
both attempts. Five supporting records remain outside those checks.
