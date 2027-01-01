# Trace a historical P6.9 confirmation matrix row

Find the printed row number in `matrix.pdf` and use it as the index into
`matrix.rows` in `matrix.json`. All **560 family, seed and arm combinations**
keep their original order. The [reading guide](matrix-reading.md) explains
signs, missing outcomes and resource limits.

## Export from the two retained results

The [accepted publication](p69-confirmation-matrix.md) identifies two complete
result files. Set `$runs` to their shared physical parent. The exporter uses
these exact relative names.

```text
p69-confirmation-matrix/confirmation-matrix.result.json
p69-confirmation-matrix-repeat/confirmation-matrix.result.json
```

Each file must be **1,973,394 bytes** with SHA-256
`a1e968677a7ff98ee0c8b43b3ed3945aef34547d3f7c835edccc9f564d06a086`.
The repeat preserves the same result. A checkout alone lacks these files.

For an authorized export, use the checkout root and an existing Python
environment with ReportLab. Choose `$new` as an unused directory under an
existing parent outside the runs tree. On Windows, supply absolute paths on
physical drive D. Avoid `..`, junctions, symbolic links and hard-linked inputs.
Keep the two trees disjoint and stable and the full manifest path within
4,096 characters.

```powershell
python -m scripts.export_matrix --runs-dir "$runs" --output-dir "$new"
```

The exporter verifies both files before decoding the common result and
again after writing the 18 derivatives. Each pass covers **3,946,788 bytes**.
It writes `manifest.json` last. Require a successful exit before using the
files. Preserve errors and partial outputs on refusal. An occupied directory
cannot serve as a fresh destination.

## Verify the 19 files

The 32 MiB combined limit includes the manifest. In `manifest.json`, check
`schema` against `p69-matrix-export-v1`, `page_count` against 16, and the
Python and ReportLab versions against the rendering environment. Compare
`inputs` with the two relative paths and identities above and with `pins` in
`matrix.json`. Match every entry in `outputs` to the actual byte count and
SHA-256 of its file. Input hashes apply to whole files. A nested JSON object
can use a different byte representation.

Check `scope.historical_only=true` in `matrix.json`. Its `matrix.schema_id`
should be `p69_complete_stored_confirmation_matrix_v1`. Inspect
each page of `matrix.pdf` and its matching SVG against the same rows.
Check arm labels, signs, decimal values and missing entries in both graphics.

| PDF pages | SVG files | Family key | Seeds per page in order |
| --- | --- | --- | --- |
| 1 | `01.svg` | `gating` | 10 |
| 2–3 | `02.svg`–`03.svg` | `replay` | 5, 5 |
| 4–6 | `04.svg`–`06.svg` | `sleep` | 4, 3, 3 |
| 7–9 | `07.svg`–`09.svg` | `schedule` | 4, 3, 3 |
| 10–14 | `10.svg`–`14.svg` | `combined` | 2 on each page |
| 15–16 | `15.svg`–`16.svg` | `parent` | 5, 5 |

## Follow a pointer

In `matrix.json`, open `matrix.rows[i]` using the printed zero-based index.
Match `family`, `seed` and `arm`. Check that `score_role` reads
`independent_confirmation_final_test`. Read `accuracy_matrix` by stage
first, task second. Every row has these four positions.

| Stage and task | Slot | Corresponding entry in the row |
| --- | --- | --- |
| A after A | `[0][0]` | `endpoints[0]` |
| B after A | `[0][1]` | Unmeasured, null value and null pointer |
| A after B | `[1][0]` | `endpoints[1]` |
| B after B | `[1][1]` | `endpoints[2]` |

For example, page 1 starts with `gating`, seed `101`, arm `ordinary_pc`.
Open `/matrix/rows/0` in the export. Its A-after-B slot has `endpoint_pointer`
`/endpoint_evaluations/1`, matching `endpoints[1].pointer`. This second address
belongs to the original report identified by `matrix.report_identity`. The
local copy at `endpoints[1].record` carries `endpoint=a_after_b`, `phase=a`
and `checkpoint=b`. Check the copy directly without fetching the report.

Trace all three records in `matrix.measured_endpoint_order`. Their report
indices follow `3*i`, `3*i+1`, `3*i+2`. Verify `role_sha256` agrees across
records for each seed and task. Each measured record retains `example_count`
of 40, `result.correct_count` and null `result.failure`. The unmeasured slot
carries reason `not_declared_before_task_b_arrival`.

Match the final mean, signed forgetting and retention columns to
`metrics.final_mean_task_accuracy`, `metrics.signed_forgetting_a` and
`metrics.retention_ratio_a`. Keep each `value` and `reason`. Read **Change in A**
from `backward_transfer_a.value` and **Direction** from its `direction` field.
`forward_transfer_b.value` is null throughout.

Check `matrix.coverage` for 2,240 slots, 1,680 measured endpoints, 560
unmeasured slots and zero failed endpoints or cells. Both **zero base** labels
preserve a null retention ratio with reason `zero_a_after_a`. Backward transfer
has 241 positive, 87 negative and 232 zero directions. Count the pair once.

The [scope audit](phase6-reporting-acceptance-audit.md) explains the three
declared endpoints. `original_fully_measured_matrix_acceptance_complete`
stays false in both `matrix` and `scope`. The
[historical graphics policy](adr/ADR-0198-render-pinned-historical-results-with-optional-graphics.md)
allows display of this saved pair. The original publication retains its own
execution and source checks. The exporter needs no final-role access.

## Verified historical export

The [bounded export](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1038#issuecomment-8280830585)
at `d8f860ff` produced 19 files totaling 2,982,770 bytes under
`artifacts/output/pdf/p69-matrix-1038/`. The manifest SHA-256 is
`8d0ca519e3e37cc2a7b134ba96b86f7b38af60ae912eafead79f5429a00dbfd2`.

Independent readback matched the two original result identities, the
112-entry historical source map and all 1,680 endpoint pointers. The PDF
and SVGs matched every displayed row, including the 560 unmeasured slots
and signed zeros. All 16 pages were inspected. Pages 8 and 15 highlight
the undefined retention ratios at rows 265 and 503. Zoom in for the full
precision of the stored fractions.
