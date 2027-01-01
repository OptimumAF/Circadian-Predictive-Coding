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
- **Timeout.** Rows 9 and 24–27 stay outside the source set. The accepted
  repeat and original share the digest at `15/22`. The [interrupted
  result](derived-report-exceptions.md) at 27 has a different digest.
  The group `15/22/27` occurs in synthetic tests only. A link to timeout
  preservation row 9 does not establish a successful run.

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

## Verified export

The [recorded check](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1127)
read 188 JSON documents from 108 supporting files. The independent readback
matched every row and all eight family summaries. Across the 95 sources
with matches, 255 of the 862 digest groups have more than one candidate.
The other 13 sources have no whole digest match.

| Family | Links to inspect in the original inventory |
| --- | --- |
| Matrix | Correction 179 references 180 and 185. Validation 186 and handoff 181 each reference 179, both audits (182 and 187), both requests (183 and 188) and the pair `184/189`. |
| Resources | Validation 35 references the two audits, two requests and `33/38`. Handoff 30 also references checkout reconciliation 28. |
| Retention | Validation 46 references correction 39, both audits and requests, and `44/49`. Handoff 41 also references earlier check 40. |
| Outcome costs | Validation 18 references journals 12, 16, 19 and 23 and the pair `15/22`. Handoff 11 also references timeout preservation 9. |
| Joined costs | Handoff 50 references validation 52 and `53/54`. Validation 52 references source 51. |
| Confirmation | Handoff 56 references validation 61, input 55 and the pair `59/64`. |
| Pilot variability | Handoff 134 references both paths in `106/108` and the result pair `143/144`. Row 109 has no registered digest match. |
| Precision | Handoff 165 references readback 168, the precision pair `149/150` and the pilot pair `143/144`. |

These references identify candidate paths. Use each original receipt for
the operation, outcome and actual costs. The lookup does not reassess any
underlying measurement.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `links.csv` | 14,481 | `ec2bbbca0ed32127f8893bc0f12e02262ad0c2ab9f173ef5afeac413f5de35c2` |
| `index.md` | 962 | `4012f79c9fdb2e9307a18541b4c097f5546671656b49767703b8b07e2d40d7c3` |
| `manifest.json` | 16,730 | `dbb5af6c03b880da8ad0714f7d004ce4ec8c03880bc17df8f0ca3a04e79c9e27` |

## Verified support links

| Family | Sources | No matches | Source/digest groups | Ambiguous groups |
| --- | ---: | ---: | ---: | ---: |
| derived-outcome-costs | 15 | 0 | 180 | 42 |
| derived-resources | 5 | 1 | 43 | 7 |
| derived-retention-costs | 5 | 0 | 63 | 9 |
| derived-cost-join | 3 | 1 | 4 | 2 |
| derived-confirmation-report | 4 | 0 | 20 | 5 |
| derived-pilot-variability | 39 | 11 | 238 | 79 |
| derived-precision-feasibility | 32 | 0 | 278 | 104 |
| derived-matrix | 5 | 0 | 36 | 7 |

Use zero-based rows in `paths.csv`. Each group counts one source and one
matched SHA-256 value, including self references. A slash keeps every
candidate for that digest. A semicolon separates groups. An empty field
means no whole lowercase digest value matched the register.

A digest match alone cannot establish a file's role, execution or
acceptance. Failed checks retain their status. The index excludes timeout
rows 9 and 24–27 as inputs, even when result 27 appears as a candidate.
