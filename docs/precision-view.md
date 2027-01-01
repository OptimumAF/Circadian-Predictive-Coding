# Check the historical P6.7 precision report

Use `precision.pdf` to find a named comparison and `precision.json` to read
the exact stored numbers. The six pages cover **58 ordered pairs**, each with
two metrics and three pilot seeds. The published checks could not certify a
0.05 half-width at ten replications per family within the fixed budget.
See [how to interpret the checks](precision-reading.md) for the assumptions,
failures and outstanding decisions.

## Locate the two report pairs

For an authorized export, start at the repository root in a Python environment
with ReportLab. Set `$runs` to the physical directory holding all four files
directly. Use both the original and the repeat in each pair.

- [Pilot](p67-pilot-variability.md) uses `p67-pilot-variability.result.json`
  and `p67-pilot-variability-repeat.result.json`.
- [Feasibility](p67-precision-feasibility.md) uses
  `p67-precision-feasibility.result.json` and
  `p67-precision-feasibility-repeat.result.json`.

| Pair | Bytes per file | SHA-256 of each file |
| --- | ---: | --- |
| Pilot | 317,173 | `c223c8f245804d71f15f708bca0a138c217ef11047dc314ad4a7584007d1ba03` |
| Feasibility | 319,140 | `b10c760c54fb2d333715dc505ccfe4f44501766ede6c6ab4f1e2b6c73c2642fe` |

Set `$new` to a fresh directory under an existing parent outside the runs
tree. Use absolute physical paths on drive D on Windows, with no `..`,
junctions or links. Keep the full manifest path within 4,096 characters.
Each input must be a regular file with one hard link. Keep both trees stable.

```powershell
python -m scripts.export_precision --runs-dir "$runs" --output-dir "$new"
```

The [graphics policy](adr/ADR-0198-render-pinned-historical-results-with-optional-graphics.md)
permits historical display. The exporter checks all four whole files
before decoding and again after writing the eight derivatives. Each pass
covers 1,272,626 bytes. It writes `manifest.json` last. On refusal preserve
the error and any partial files. An occupied path cannot be reused.

## Verify all nine files

After a successful exit, check the combined size against the 32 MiB limit,
including the manifest. In `manifest.json`, check `schema` against
`p67-precision-export-v1`, `page_count` against 6 and the Python and ReportLab
versions against the rendering environment. Match the four `inputs` and
the `pins` in `precision.json` to the table. Check each entry in `outputs`
against that file's byte count and SHA-256.

Open all six pages of `precision.pdf` alongside their matching SVGs. Look for
a missing control, reversed arm order, clipped label or shifted seed heading.
Displayed floats use six significant digits. Keep tiny differences and
negative signs. Seed labels and counts retain their integer values.

| Page | Family | Metric rows | Conditional forecasts | Unresolved |
| --- | --- | ---: | ---: | ---: |
| `01.svg` | Gating | 2 | 1 | 1 |
| `02.svg` | Replay | 6 | 5 | 1 |
| `03.svg` | Sleep | 6 | 2 | 4 |
| `04.svg` | Schedule | 18 | 8 | 10 |
| `05.svg` | Combined | 44 | 38 | 6 |
| `06.svg` | Parent | 40 | 36 | 4 |

## Trace a row without recomputing it

1. Match `pilot.vectors` to `feasibility.vectors` in order by `family`, `left`,
   `right` and `primary_metric`. Each seed column gives **left minus right**.
   **Accuracy** means `final_mean_task_accuracy`. **Forget A** means
   `signed_forgetting_a`. Gating keeps `signed_forgetting` in
   `original_metric_field`.
2. Check the three seed/value entries in `projection.pilot_summary.observations`
   against the [development ledger](development-ledger-view.md) if its
   verified `ledger.json` is available. This is a separate cross-check. For
   each family, seed and arm pair in `paired_differences`, look up the field
   named by `original_metric_field` in `differences`. Verify each seed, value
   and null reason. Match `original_pair_provenance` in seed order, including
   null pointers for the 12 projected gating and replay pairs.
3. Match each `projection` to the corresponding `precision.pilot`. The
   retrospective pilot supplies the sample SD, projected SE and conditional
   marginal and simultaneous half-widths. `Joint scale` shows the simultaneous
   forecast. The two `Half-width` columns come from feasibility. Read the one
   before `Fixed N` for normal sensitivity and the one before `Sufficient N`
   for the bounded check.
4. Check all **116 vectors and 348 observations**. The 26 unresolved rows
   keep their raw values and SD, including roundoff. Their six conditional
   values show `n/a` on the page and `null` in JSON. The bounded columns remain
   populated. The other 90 rows have conditional projections.

`pilot.input_bindings.complete_development_ledger` identifies the complete
historical result. Verify that identity against the development manifest's
source pins. The smaller `ledger.json` has separate branch hashes. Check
`feasibility.complete_original_pilot_identity` against the pilot row above.
Both full identities use sorted, two-space-indented ASCII JSON with a final LF.

Use `scope` and `feasibility.work_budget` to check roles and costs. Ten
replications per family would allow at most 15,620 optimizer updates within
the 16,000 cap. Repeats add no independent observations. The sample-size
decision and confirmation access remain outstanding.

## Verified historical export

The [bounded export](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1033#issuecomment-8280617217)
at `09d36ff8` produced nine files totaling 874,120 bytes under
`artifacts/output/pdf/p67-precision-1033/`. The manifest SHA-256 is
`480f8407335fa5efd4bd19ff3a52ec11b68057b42b1b0bf55688f78772eba1b8`.

Independent readback matched both complete report pairs and all 348 pilot
observations in the [development ledger](development-ledger-view.md). All
116 statements matched the PDF and SVGs in order. All six pages were
inspected. Zoom in on the combined and parent tables for the small exponents.
The 26 unresolved observations of spread and 90 forecasts above target
leave the historical decision unchanged.
