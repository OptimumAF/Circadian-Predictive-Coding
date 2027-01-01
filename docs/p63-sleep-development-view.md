# Read the historical P6.3 sleep development scores

Across development seeds **67, 71 and 73**, `structure_only` tied
`neutral_sham` on final A accuracy throughout and missed one extra B example
on seed 71. The [published table](p63-sleep-factor-development-results.md)
also shows how a higher starting accuracy can raise signed forgetting.

## Export the scored pair

Only the development command includes outer-selection scores. The
[training-only preflight](p63-sleep-preflight-view.md) uses the same output
names, so give each export its own directory. From the repository root,
use an environment with ReportLab and authorization for these six files.

Set `$runs` to the physical parent of `p63-sleep-factor-development` and
`p63-sleep-factor-development-repeat`. Each supplies
`sleep-factor-development.request.json` (7,764 bytes),
`sleep-factor-development.result.json` (58,476) and
`sleep-factor-development.audit.json` (735). Set `$new` to a fresh path
under an existing parent outside the runs tree. Use stable absolute local
paths up to 4,096 characters without `..`, links or junctions. Each input
must be a regular file with a single hard link.

```powershell
python -m scripts.export_p63_sleep_development --runs-dir "$runs" --output-dir "$new"
```

The exporter checks each size and SHA-256 before reading the values and
after writing (133,950 bytes per pass). Each audit binds its own request and
result. The exporter checks the declared adapter and 16 source pins.
The exporter hashes `result.train_facts` as sorted UTF-8 JSON with two-space
indentation and a final LF. It requires the preflight digest but needs no
preflight files.

Preserve errors and partial files if the exporter refuses. Wait for a successful
exit before using the manifest, since the last input check follows writing.
Read back all four files (8 MiB combined limit).

- In `manifest.json`, check schema `p63-sleep-development-export-v1`, all six
  inputs against the [register](../constraints/published-run-environments-2026-10-06.publications.json)
  and each derivative's size and SHA-256 against its bytes. The environment
  here describes the export. The requests describe the historical workers.
- `sleep.json` keeps the full result once, requests without launch commands,
  both audits (first then repeat), pins, scope and published labels.
- Inspect `sleep.pdf` and `sleep.svg` against the full-precision JSON. Check
  all 27 rows and nine contrasts for sign, rounding and missing ratios.

## Read within each seed

The [protocol](p63-sleep-factor-development.md) required every training cell
to match before outer scoring. Only the A-inner guard could accept sleep.
Final roles and ten reserved confirmation seeds stayed sealed. The repeat
reproduced identical result bytes on the same three seeds.

In `result.scored_seeds`, compare the nine `arms` by seed and name.
Backpropagation and ordinary predictive coding (PC) at widths 8 and 12
skipped sleep. `pc_8` matched `neutral_sham` on all three accuracies.

| Column | Meaning |
| --- | --- |
| A/A | A outer accuracy at the A boundary, after any sleep |
| A/B, B/B | A and B outer accuracies after B training |
| Mean | (A/B + B/B) ÷ 2. Each task counts equally despite 24 A and 12 B examples |
| Forget | A/A − A/B. A negative value means A improved |
| Retain | A/B ÷ A/A. Seed 67 `pc_12` starts at zero, so the ratio is `null`. Seed 67 `pc_8` reaches 2.2 |

The three `contrasts` per seed give **left minus right** on the first five
measures. The primary differences are ΔMean and ΔForget. For structure minus
neutral, seed 67 gained .083333 on A/A but tied on both final accuracies.
The higher starting point alone raised signed forgetting by .083333. Seed 71
lost one B example (ΔMean −.041667). Seed 73 tied.
Homeostasis minus neutral and gated reset minus gated sham tied throughout,
despite parameter and chemical changes respectively.

The `published` block credits the guide by path and SHA-256. For structure
minus neutral it quotes **−.013889** for average ΔMean (sample SD .024056)
and **+.027778** for average ΔForget (sample SD .048113). Three seeds give
little evidence about uncertainty. These figures describe the sample only.

## Account for work separately

Each worker completed 648 wake updates (12 A + 12 B per cell), zero replay,
15 accepted sleep attempts (30 A-inner checks) and 81 outer evaluations
covering 1,620 examples. PC and circadian cells each used 48 latent loops
and 2,592 example-iterations.
In each seed, the structure arm split from width 8 to 9 (33 to 37 parameters)
and pruned back to width 8 (33 parameters).
The width-12 controls had 49 parameters and different compute per update.

| Worker | Audit elapsed (s) | Sampled peak RSS (bytes) |
| --- | ---: | ---: |
| First | 0.485 | 43,401,216 |
| Repeat | 0.473 | 43,446,272 |

The 120-second cap applied to the child. The audit also timed launch,
validation, writing and hashing. Sampling every 5 ms can miss brief peaks,
so the 256 MiB check applies to observed RSS. The audits give no per-arm
time or memory.

[ADR-0198](adr/ADR-0198-render-pinned-historical-results-with-optional-graphics.md)
limits this view to historical presentation. It cannot establish causation,
authorize another study or qualify the release.

## Verified local export

The [historical export](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1026#issuecomment-8280183677)
at `30651283` produced 156,153 bytes under
`artifacts/output/pdf/p63-sleep-development-1026/` with Python 3.12.16 and
ReportLab 4.4.10. The manifest SHA-256 is
`9af045f5bb6787e44107c71c6e811840263583a76da3b230f0527f0e2aefdb83`.

A separate check matched all six identities to the earlier byte receipt,
recovered the training reference and both audits, and reconciled the full
table with the publication at six decimals. PDF and SVG text retained the
missing ratio, ratios above one, negative differences and descriptive SDs.
The full-page PNG in `artifacts/runs/p63-development-presentation-1026/`
showed no clipped rows or missing labels.
