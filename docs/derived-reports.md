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

## Verified report index
