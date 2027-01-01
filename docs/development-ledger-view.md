# Inspect the historical P6.12b1 development ledger

Use this view to locate any arm or ordered contrast from the six fixed
pilots. The [reading guide](development-ledger-reading.md) explains the
comparisons. The [accepted ledger](p612-development-findings.md) records
the original derivation, including its failed fixture and type checks.

## Export from two retained copies

For an authorized export, use the checkout root and an existing Python
environment with ReportLab. Set `$runs` to the physical directory containing
both `p612-development-findings.result.json` and
`p612-development-findings-repeat.result.json`. Each file must be
**43,831,409 bytes** with SHA-256
`1e58fc0d835af4b01558524eb6fcdf6c713a5ed830fbbcedef3bda8937172f87`.
A clean checkout alone lacks these retained files.

Set `$new` to an unused directory name under an existing parent outside the
runs tree. Use absolute physical paths on D: on Windows. Avoid `..`, junctions,
symbolic links and hard-linked inputs. Keep both trees stable throughout.

```powershell
python -m scripts.export_development_ledger --runs-dir "$runs" --output-dir "$new"
```

The exporter checks both whole files before decoding the shared ledger once
and checks both again after rendering. It writes `manifest.json` last. On
failure preserve the error and any partial output. Never reuse the directory.
The [historical rendering policy](adr/ADR-0198-render-pinned-historical-results-with-optional-graphics.md)
limits this command to display. It reads the accepted ledgers directly and
leaves the original validators and scientific readers idle.

## Check the 15 files

After a successful exit, verify the manifest's input and output byte counts
and SHA-256 values. Check the Python and ReportLab versions and the page
count of 12. The 32 MiB combined output limit includes the manifest.

- `ledger.pdf` and `01.svg` through `12.svg` present each family on two
  consecutive pages, first the scored arms and then the ordered pairs.
- `ledger.json` retains the full numerical precision, nulls and negative
  values. Check all 168 `cells` and 174 `paired_differences` in order.
  Compare each of those arrays, `coverage` and `interpretation` with
  `scope.source_branch_sha256`. Use sorted keys, compact separators, ASCII
  JSON escapes, finite numbers only and no trailing newline.
  Each pair subtracts the right arm from the left within one seed.
  The 162 stored contrasts point into the corresponding original result.
  For the 12 gating and replay projections, `origin` explains the null
  `result_pointer`. Follow the two matching arm cells to their source rows.
- The `costs` array separates 12 development audits from eight train-only
  preflight audits. Within each stage keep `original` and `repeat` separate.
  Match request, result and audit identities by family and attempt.
  Distinguish planned work from recorded counts. Elapsed time covers the
  worker and surrounding checks. Sampled peak RSS describes the worker
  process and can miss brief peaks. Gating and replay have unknown peak RSS.

## What the ledger supports

All scores use outer-selection data. The word `final` in
`final_mean_task_accuracy` refers to the two-task endpoint. Gating and
replay share three seeds, so 18 family/seed entries represent 15 distinct
sources. Repeats add no independent observations. The view supplies no
intervals, pooled ranking or candidate selection.

The fixed grid covers only part of the historical search. Earlier unsuccessful
campaigns and the [separate synthesis failures](p612-complete-findings.md)
remain part of the record. The family stays in Review. Human approval gates
for reserved data and release still apply.
