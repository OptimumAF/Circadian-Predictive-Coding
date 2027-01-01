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

Elapsed time includes launch and result checks. The limits were 120 seconds
and 256 MiB per worker. Each worker had ten RSS samples at 5 ms intervals,
which can miss shorter peaks. Arm-level costs remain unknown. Width-12
references used more parameters and different compute per update.

Only the requests declare Python and NumPy versions. The complete original
environment remains unknown. [ADR-0198](adr/ADR-0198-render-pinned-historical-results-with-optional-graphics.md)
limits reproduction to a historical display of the pinned records. It
grants no authority to rerun the study or qualify the current release.
