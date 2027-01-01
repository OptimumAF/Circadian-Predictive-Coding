# Trace the files behind eleven historical reports

Start with the [presentation routes](presentation-evidence-routes.md#reports-derived-from-earlier-publications).
Choose one of the eleven `derived-*` families marked **Partial**. Use the
[result pairs](derived-report-pairs.md) to identify the body behind a
published view. Find its requests, audits and earlier attempts in `paths.csv`.
The index checks file identities. The original reports retain their own
acceptance criteria and measurement limits.

## Find the supporting records

1. Look up the family in **Family inventory** below. In **Primary reports**,
   choose an accepted row number. Find it in the `row` column of
   `paths.csv`. Rows start at zero in register order. The CSV header
   occupies line one, so row zero appears on line two.
2. Read `path` relative to the checkout root. For a lookup under the supplied
   runs root, strip just the `artifacts/runs/` prefix. Compare `bytes` and
   `sha256` with the matching entry in the manifest. Follow each space-separated
   position in `matching_rows` to another path with the same byte count
   and digest anywhere in this index. A blank means there is no other match
   among these 190 paths. A repeated report adds no independent seeds.
3. Filter on the exact `family` name. Keep the `primary` rows for the pair.
   Filter on `primary=no` for **Other paths**. Read the file's `role`
   alongside `publication` to distinguish an audit of a failed attempt
   from a repeat result. The register's `origin_kind` counts 155 observations,
   20 audits, eleven requests and four journals. An observation can be a
   snapshot. A request records intent. Check the original acceptance record
   before treating any output as published.

**With matches** counts paths that have at least one counterpart, including
cross-family matches. Count each path once regardless of its number of
matches. For example, the [cost join](p611-confirmation-cost-join.md) has five paths.
Its two complete results share an identity. The standalone projection has
a different scope. The [compact cost input](cost-index.md) falls outside
those five. The [fixed and current findings](findings-publication-links.md)
also stay separate. Their five and 33 registered paths have their own
publication history.

The [exception guide](derived-report-exceptions.md) traces the failed checks
and timeout. **Failed** and **Timeout** count affected paths. One interrupted
attempt may leave several. The [outcome and cost timeout](p610-outcome-cost-presentation.md#repaired-revision-same-gates-and-budgets-preserved-timeout)
left five partial files and an outstanding claim. The killed child's terminal
counts remain unknown. Matching those bytes preserves the failed attempt.
The [precision limits](precision-reading.md) also stand. All 90 available
forecasts missed the target and 26 remain unavailable.

## Export a local index

For a separately authorized export, set `$runs` to the physical parent
of the registered run folders. Choose an unused directory `$new` below
an existing parent outside that tree. Use absolute local paths on D: on
Windows. Keep the two trees disjoint and stable. Avoid links, junctions,
`..` and hard-linked inputs. From the checkout root use

```powershell
python -B -m scripts.export_derived_reports --runs-dir "$runs" --output-dir "$new"
```

The exporter uses [register](published-experiment-register.md) blob
`5e60a55791f8ad21e1687b1468428e2687cb29c2`. It checks the size and SHA-256
of each named file twice in chunks of at most 64 KiB. Each pass covers
696,611,006 bytes with a maximum of 112,635,395 bytes per file. JSON and
JSONL receive byte checks only. The [inventory](research-publication-inventory.md)
provides a separate metadata lookup without opening any saved study.
The second pass follows the two output writes. A late mismatch leaves
the files incomplete even if both tables appear readable.

Require exit zero and a complete `manifest.json` written last (64 KiB maximum).
Check schema `derived-reports-v1`, the Python version and all named identities
under `inputs` and `outputs`. Verify the byte counts and SHA-256 values of
`paths.csv` (128 KiB maximum) and `index.md` (32 KiB maximum) in UTF-8,
including the final LF. Ordinary refusals exit 2. Preserve partial files and
use a fresh destination for any subsequent authorized export.

## Verification scope

On January 1, two [physical passes](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1089)
matched all 190 registered identities. The first table check stopped at row 68
because it inferred roles from filenames. Nine of the 20 audits lack the
`.audit.json` suffix. The [register-based checks](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1095)
matched the complete CSV and index byte counts and digests, all 190 rows,
the 11 family summaries and the 11 result pairs. They use registered roles
and the two guides to check the labels. They read no saved study bodies.

The 22 failed paths and five timeout paths include copies and preservation
records. The 11 accepted pairs account for 22 primary paths. The other 141
paths provide supporting records. A byte match leaves the original scientific
and presentation limits in place.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `paths.csv` | 40,295 | `20f95d749108cc3ddab7aa60073ae2a47272f89252d10de274ebb574ed488805` |
| `index.md` | 3,712 | `cf5c435a9cea2f6fd71d938e9f249fe284b49006ce6682f8c50b7d0d47b3e5b7` |
| `manifest.json` | 29,831 | `eee87e632f08d8e413dd6cb5f18167364304bb9632ef6f86cdabad9245e30b66` |

## Verified report index

### Family inventory

Find each position in the `row` column of `paths.csv`, starting at zero.
Primary and Other paths list those positions in register order.
With matches counts paths sharing size and SHA-256 with another path
anywhere in this inventory. Failed and Timeout count preserved paths
among Other paths. Several paths can document one attempt.

| Family | Paths | Primary | Other paths | With matches | Failed | Timeout |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| `derived-outcome-costs` | 28 | 15, 22 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 23, 24, 25, 26, 27 | 4 | 0 | 5 |
| `derived-resources` | 11 | 33, 38 | 28, 29, 30, 31, 32, 34, 35, 36, 37 | 2 | 0 | 0 |
| `derived-retention-costs` | 11 | 44, 49 | 39, 40, 41, 42, 43, 45, 46, 47, 48 | 2 | 0 | 0 |
| `derived-cost-join` | 5 | 53, 54 | 50, 51, 52 | 2 | 0 | 0 |
| `derived-confirmation-report` | 10 | 59, 64 | 55, 56, 57, 58, 60, 61, 62, 63 | 2 | 0 | 0 |
| `derived-confirmation-activity` | 13 | 71, 77 | 65, 66, 67, 68, 69, 70, 72, 73, 74, 75, 76 | 2 | 2 | 0 |
| `derived-confirmation-findings` | 11 | 81, 84 | 78, 79, 80, 82, 83, 85, 86, 87, 88 | 2 | 0 | 0 |
| `derived-development-findings` | 15 | 97, 103 | 89, 90, 91, 92, 93, 94, 95, 96, 98, 99, 100, 101, 102 | 2 | 2 | 0 |
| `derived-pilot-variability` | 41 | 143, 144 | 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142 | 20 | 13 | 0 |
| `derived-precision-feasibility` | 34 | 149, 150 | 145, 146, 147, 148, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178 | 16 | 5 | 0 |
| `derived-matrix` | 11 | 184, 189 | 179, 180, 181, 182, 183, 185, 186, 187, 188 | 2 | 0 | 0 |

### Primary reports

Use the [report pair guide](derived-report-pairs.md) to check which
copies each presentation used. Grouping uses family, byte count and
the full SHA-256. The CSV also records matches outside these groups.
A snapshot or a timed-out result keeps its original status even when
its bytes match an accepted copy. The register and publication guides
supply the roles. Repeats add no independent seeds.

| Family | Accepted rows | Repeat rows | Bytes each | SHA-256 |
| --- | --- | --- | ---: | --- |
| `derived-outcome-costs` | 22 | 15 | 39956601 | `5ba4d44772838113a244807b2033e8e24ef3a77ec8fe74bb967b795f7f1d4bfd` |
| `derived-resources` | 38 | 33 | 15490091 | `46b923ad046a2c980f60a6d2d6fc16f9415c7cfe1787893c2078c2263091821f` |
| `derived-retention-costs` | 49 | 44 | 17804510 | `3338c308a36425a82716e831bd276c46f6d2a2936d27afaec4930c239d04b970` |
| `derived-cost-join` | 54 | 53 | 112635395 | `214ce7ad00f61ca1aac8f85ad1381f50e9fc4235baeec59d7daf6043cc7d81dd` |
| `derived-confirmation-report` | 64 | 59 | 7537678 | `363ed97dba808281d13224526b4b36614ae452188cade256992b530b6ab03088` |
| `derived-confirmation-activity` | 77 | 71 | 36742525 | `8b57d61b8728a1b83f046abddd3f9a4be4e994b600744e7f82fdde43f239a24c` |
| `derived-confirmation-findings` | 81 | 84 | 9069422 | `89de3237ac7deb6ca443d3e2f9a19038331f322ab3659763e785b4dabdecad95` |
| `derived-development-findings` | 103 | 97 | 43831409 | `1e58fc0d835af4b01558524eb6fcdf6c713a5ed830fbbcedef3bda8937172f87` |
| `derived-pilot-variability` | 144 | 143 | 317173 | `c223c8f245804d71f15f708bca0a138c217ef11047dc314ad4a7584007d1ba03` |
| `derived-precision-feasibility` | 150 | 149 | 319140 | `b10c760c54fb2d333715dc505ccfe4f44501766ede6c6ab4f1e2b6c73c2642fe` |
| `derived-matrix` | 189 | 184 | 1973394 | `a1e968677a7ff98ee0c8b43b3ed3945aef34547d3f7c835edccc9f564d06a086` |
