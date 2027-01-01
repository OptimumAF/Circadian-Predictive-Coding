# Trace the historical P6.11 confirmation intervals

Find a contrast in `intervals.pdf`, then locate its ten observations in
`intervals.json`. The pages show **116 paired primary statements**, including
the eleven with unavailable intervals. See the
[reading guide](intervals-reading.md) for uncertainty and historical limits.

## Locate the two accepted results

For an authorized export, use the checkout root with Python and ReportLab.
Set `$runs` to the physical parent of the two accepted files in the
[published report](p611-confirmation-report.md).

```text
p611-confirmation-report/confirmation-report.result.json
p611-confirmation-report-repeat/confirmation-report.result.json
```

Each file must be **7,537,678 bytes** with SHA-256
`363ed97dba808281d13224526b4b36614ae452188cade256992b530b6ab03088`.
Keep both retained reports private. A clean checkout lacks these files.

Set `$new` to a fresh leaf under an existing parent outside the runs tree.
On Windows use absolute physical paths on drive D. Keep both trees disjoint
and stable. Avoid `..`, junctions, symbolic links and hard-linked inputs.
Keep the full manifest path within 4,096 characters.

```powershell
python -m scripts.export_intervals --runs-dir "$runs" --output-dir "$new"
```

The exporter verifies both entire files before decoding the common report
and again after writing the eight derivatives. Each pass covers **15,075,356
bytes**. It writes `manifest.json` last. Require a successful exit before
readback. On refusal, preserve the error and any partial files. Keep occupied
destinations intact.

## Verify the nine exported files

The 32 MiB combined limit includes the manifest. In `manifest.json`, check
`schema` against `p611-intervals-export-v1`, `page_count` against 6 and the
recorded Python and ReportLab versions against the rendering environment.
Match manifest `inputs` and the `pins` in `intervals.json` to the names,
lengths and SHA-256 values above. Check each of the eight `outputs` against
its actual byte count and SHA-256.

Inspect every page of `intervals.pdf` and its matching SVG next to the same
family in `intervals.json`. Verify each label, sign, integer, bound and null.
Read in source order. Each pair contributes a row for final mean task accuracy
and a row for signed forgetting on A.

| PDF page | SVG | Family key | Ordered pairs | Primary rows |
| --- | --- | --- | ---: | ---: |
| 1 | `01.svg` | `gating` | 1 | 2 |
| 2 | `02.svg` | `replay` | 3 | 6 |
| 3 | `03.svg` | `sleep` | 3 | 6 |
| 4 | `04.svg` | `schedule` | 9 | 18 |
| 5 | `05.svg` | `combined` | 22 | 44 |
| 6 | `06.svg` | `parent` | 20 | 40 |

## Trace a printed row

1. In `families`, locate the family by `name`. Under `contrasts`, match `left`
   and `right` in order. Read the two `metrics` with `primary_endpoint=true`.
   Match **Metric** to `metric` and **Prefer** to `preferred_direction`. Keep
   `final_mean_task_accuracy` and `signed_forgetting_a` in accuracy fractions.
2. Under `summary`, check Planned and Observed against `planned_seed_count`
   and `observed_seed_count`. Compare Mean to `mean`, Sample SD to
   `observed_sample_standard_deviation` and Std. error to `standard_error`.
   Check `observations` against the page's seed heading in source order.
3. Check each Lower and Upper against its own `lower` and `upper`. Read
   `marginal_interval` first and `simultaneous_interval` second. Verify the
   stored `confidence_level` and `statement_count` on each available object.
   Preserve raw decimals and signed zeros, including tiny differences.
4. All 105 available simultaneous intervals include zero. The other 11 rows
   show four literal `null` bounds and `interval_status=zero_observed_variance`.
   Match the affected statements to all seven named arm pairs in the
   published eligibility table. Keep all ten observations.

## Check the complete numerical record

Check `coverage` for 560 cells, **336 arm vectors and 290 contrast vectors**.
The 626 vectors retain 6,260 positions, 935 negatives and two nulls.
Check `interval_status_counts` for 535 `estimated`, 35 `zero_observed_variance`,
54 `descriptive_only` and 2 `incomplete_observations`. Both incomplete vectors
retain `retention_ratio_a` observations with reason `zero_a_after_a`. Read
their `observed_mean` separately from the null planned `mean`.

## Check identity and pairing

Verify `scope.families_sha256` over `families` alone. Check
`scope.analysis_contract_sha256` over `analysis_contract`. Use sorted compact
ASCII JSON, finite numbers, `,` and `:` separators and no trailing newline.
Preserve array order and signed zeros. `scope.analysis_identity` identifies
the original full analysis. `scope.cost_vector_identity` identifies the compact
cost vector. These full-body references use sorted two-space ASCII JSON and
a final LF.

These joins use previously verified public views. The exporter reads only
the accepted pair.

- In the [matrix](matrix-view.md), match `matrix.report_identity` to both
  pins by digest and length (`byte_count` versus `bytes`). Match contract
  hashes. Join each arm's observations by family, seed, arm and metric to
  `matrix.rows` and compare `value` and `reason`. Use `endpoints[].pointer`
  to recover report order. Match all 1,680 `record` objects as a compact
  array to `scope.endpoints_sha256`.
- In the [pilot](precision-view.md), match `pilot.original_analysis_contract`
  to `analysis_contract`. Match `pilot.vectors` and `feasibility.vectors` by
  `family`, `left`, `right` and `primary_metric`. Gating uses its legacy name
  only in `original_metric_field`. Read `seeds` from `analysis_contract.families`
  for confirmation. Keep development observations and forecasts separate.

Check `replication` for 50 distinct source seeds. The repeat adds none.
Check `scope.historical_only=true`. Keep raw role, sample, cost, command and
host records private. Readback grants no fresh final access.

## Verified export

The first SVG attempt stopped when the renderer encountered a plain string
for the alternate background. A four-row synthetic check exercised both
colors through PDF and SVG before the corrected export at `44f043b3`.

The January 1, 2027 readback matched the matrix and pilot links, all 626
vectors, 6,260 observation positions, 935 negatives, two nulls and every
primary row. It checked the identities of all eleven unavailable intervals.
All six pages retained their labels and figures despite Symbol and ArialUnicode
display font warnings during rasterization. Zoom in on combined and parent
to read the original decimals. The nine files total 1,114,057 bytes.

- `intervals.pdf` SHA-256 `5841809d4b29764a7b16016418e2304c0a8f0ca28befa8cd6d2173b7f08717f0`
- `manifest.json` SHA-256 `65c3193f8e8e5ce422cd222982734cb4d7218e71b583f0bdc57a3d8556ec4730`
