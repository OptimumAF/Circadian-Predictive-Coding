# Read the historical P6.3 sleep preflight

The [published preflight](p63-sleep-factor-preflight-results.md) checked
whether a fixed matrix could train through one guarded boundary. The page
shows **27 training cells and 15 sleep attempts**. Each development seed
(67, 71, 73) contributes nine arms. Only five arms per seed attempted sleep.

## Export once from retained files

Use the repository root and a Python environment with ReportLab for graphics.
The [publication register](../constraints/published-run-environments-2026-10-06.publications.json)
lists six required files under `artifacts/runs`. Point `--runs-dir` to the
physical directory containing both `p63-sleep-factor-preflight` and
`p63-sleep-factor-preflight-repeat`. Each must contain these exact files.

| File | Bytes per directory | Purpose |
| --- | ---: | --- |
| `sleep-factor-preflight.request.json` | 7,139 | Frozen manifest and source declarations |
| `sleep-factor-preflight.result.json` | 45,189 | Full ordered grid, identical in both processes |
| `sleep-factor-preflight.audit.json` | 616 | Links to that process's request and result, time and memory |

For an authorized export, set `$runs` and `$new` to absolute local paths
of at most 4,096 characters each.
Choose a fresh output directory under an existing parent outside the runs
tree. Keep the trees isolated and stable throughout. Use physical paths
without `..`, junctions or links, including hard links to the inputs.

```powershell
python -m scripts.export_p63_sleep_preflight --runs-dir "$runs" --output-dir "$new"
```

The exporter checks all 105,888 bytes against individual sizes and SHA-256
pins before interpretation and checks all six again after writing. Missing or
changed inputs, an occupied destination or a failed export invalidate the
attempt. Preserve partial files and the error. After a successful exit,
verify these four files (8 MiB combined limit).

- `manifest.json` records input and output sizes and hashes and the rendering
  environment. Check the six inputs against the register and the three
  derivatives against their recorded hashes.
- `sleep.json` preserves one complete result, both audits and both requests
  without their launch commands, plus input pins and historical scope.
  Read the audit and request arrays in first-run then repeat order.
- `sleep.pdf` and `sleep.svg` show the same page. Check rounded labels against
  the full numerical record.

## Read the guard decisions

The [contract](p63-sleep-factor-preflight.md) gave each cell 12 wake updates
on A and 12 on B, totaling 648 updates per process with zero replay. B arrived
after the A-boundary decisions. Only the five circadian arms used the 24-row
A-inner guard. Read the original “for every arm” as “for every arm with a
recorded guard”. The four backprop and ordinary PC references at widths 8
and 12 have no sleep event or guard score. Omit these cells when counting
acceptances or comparing guard readings.

The 15 pairs of before/after readings account for 30 evaluations. All tied
and passed the zero-drop rule, including the 1/3 tie on seed 67. Compare
neutral sham with ordinary PC for parameter parity. Check structural proposals
against applied changes. The split reached width 9 before pruning back to 8.
Homeostasis changed parameters at fixed width. The gated reset changed
chemical state while matching its gated sham's boundary parameters. The
published forced rollback came from a separate regression test. Neither
worker recorded a rollback.

Outer-selection and final values stayed sealed, as did independent confirmation
seeds. The repeat checked byte agreement on the same three seeds. The record
provides no uncertainty interval or downstream accuracy, retention or causal
estimate.

## Compare whole-worker costs

| Historical process | Elapsed seconds | Starting RSS (bytes) | Sampled peak RSS (bytes) |
| --- | ---: | ---: | ---: |
| First | 0.440 | 38,404,096 | 42,614,784 |
| Repeat | 0.448 | 38,600,704 | 42,672,128 |

The 120-second timeout applied to the worker process. The audit clock also
covered launch, result checks, writing the result and computing the hashes.
The worker memory limit was 256 MiB. Each worker had ten RSS samples at 5 ms intervals,
which can miss shorter peaks. Arm-level costs remain unknown. Width-12
references used more parameters and different compute per update.

Only the requests declare Python and NumPy versions. The complete original
environment remains unknown. [ADR-0198](adr/ADR-0198-render-pinned-historical-results-with-optional-graphics.md)
limits reproduction to a historical display of the pinned records. It
grants no authority to rerun the study or qualify the current release.

## Historical display check

The [January 1, 2027 export](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1020#issuecomment-8279915566)
used the six original files verified by the [identity check](p63-saved-identities.md).
The retained output directory is `artifacts/output/pdf/p63-sleep-preflight-1020`.
This local export used Python 3.12.16 and ReportLab 4.4.10. Those versions
describe the presentation environment only.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `manifest.json` | 1,639 | `6c736da06e0bcebae8d3e705c34f6ab32daa7f3080fc46d3740dfef8a7ef0c1e` |
| `sleep.json` | 65,608 | `767867e48f3a39d459afbeca788fcbd2ce3818c46d454ad9f5bbdb1b497cdf2e` |
| `sleep.pdf` | 7,365 | `651a35fea06c3f6a4a421a1707bc694929d103a9d9fcb5e489510e481e7dc9cd` |
| `sleep.svg` | 37,141 | `264896a1149f2313911ead14424c12cf57c8de4b1a3b0c68aa19b0be20d6370c` |

A separate check matched all six input pins, the two audit links and the three
output hashes. Serializing the complete numerical result and both audits in
the original format recovered the registered bytes. PDF and SVG text agreed
on the seed labels, paired readings, event counts and worker costs. The
full PDF page was also checked visually. These checks cover the retained
display. They add no experiment, independent seed or new evidence about
generalization. The [presentation routes](presentation-evidence-routes.md#development-studies-and-confirmation)
list this family as **Later**. Check that the exact saved output is available
before citing a figure.
