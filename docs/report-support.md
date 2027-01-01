# Trace a report’s supporting records

Use `links.csv` beside the [190-path inventory](derived-reports.md).
Find `source_row` in the inventory’s zero-based `row` column. Match the family and
`source_sha256` to the inventory, then read its path, role and
publication status.
The 108 sources include four journals (12, 16, 19, 23). `documents` counts
JSON documents, one per record in a journal.

## Follow the five matrix records

Filter on `derived-matrix`. Follow these five rows in workflow order.
Use the [matrix guide](p69-confirmation-matrix.md#prospective-source-and-correctness-evidence) to interpret each role.

| Source row | What to check |
| ---: | --- |
| 185 | Source freeze before fixtures. Keep its prospective flags. |
| 180 | Initial correctness receipt with the original command quoting. |
| 179 | Corrected quoting and fresh static checks. Keep both versions. |
| 186 | Publication validation. Look up the two requests and audits in the [worker receipts](report-receipts.md). |
| 181 | Handoff validation. Compare the [recorded preservation checks](p69-confirmation-matrix.md#actual-publicationreadback-protocol) with the publication record. |

For each source, split `targets` at semicolons. Each group represents one
distinct digest found as a whole lowercase SHA-256 string in a JSON value.
Repeated mentions collapse. A slash separates candidate paths for the same
digest. Look up **every** candidate in `paths.csv`, including the source
itself if listed. For example, a reference to the matrix result digest
would give `184/189`. Use the attempt’s request and audit to tell repeat
184 from original 189. The link alone cannot identify which was used.

All 190 rows can appear as candidates. The lookup skips the bodies of 77
other records and five timeout paths. A blank `targets` field means no
registered digest matched under this rule. Keys, partial strings and
references outside the register can still matter. Links give
no field location, execution proof or independent scientific validation.

## Keep failures and timeouts separate

- **Failed checks.** Pilot rows 106 and 108 preserve the same v2 audit
  operation under two paths. The [producer check](derived-report-exceptions.md#publication-lookup)
  stopped before dispatch. Keep both paths and count the attempt once.
- **Timeout.** Rows 9 and 24–27 stay outside the source set. A candidate
  group `15/22/27` includes the [interrupted result](derived-report-exceptions.md).
  Its audit preceded the 240-second timeout. Use 15 and 22 for the accepted
  repeat and original. Digest lookup leaves 27 unopened and excluded.

## Export under separate authorization

Set `$runs` to the parent of the registered run folders. Use stable,
disjoint physical trees with absolute paths on D: on Windows. Choose
a fresh output leaf below an existing parent. From the checkout root run

```powershell
python -B -m scripts.export_report_support --runs-dir "$runs" --output-dir "$new"
```

Each pass checks the 108 selected files only. The second follows `links.csv`
and `index.md`. Check `manifest.json` last for `report-support-links-v1`,
input and output sizes and digests. Preserve partial writes on refusal.

## Verified support links
