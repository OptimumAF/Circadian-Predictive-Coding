# Match a saved report to the Markdown people read

Start with one family in the index below. In `receipts.csv` keep the
**original and repeat** on separate lines. Each line connects one saved
request to the completion audit for that attempt and to both report files.
Four families give eight publications and 32 physical inputs.

## Find one receipt

Find `derived-confirmation-report`. CSV rows 6 and 7 have requests of 26,104
and 26,111 bytes. Rows start at zero. Add two for the original CSV line.
After sorting use the exact `family` and `attempt`.

1. Open the [190-path inventory](derived-reports.md#primary-reports) and its
   `paths.csv`. Original row 6 here maps to **64** there. Repeat row 7 maps
   to **59**. Match `primary=yes`, publication `accepted` or `repeat` and the
   full path. Register order can reverse the pair.
2. Use the [result path](derived-report-pairs.md#derived-confirmation-report)
   to find that attempt's request and audit. Compare `*_bytes` and
   `*_sha256`. The first inventory check stopped at row 68 after
   guessing roles from names. Nine of twenty audits lack the usual suffix.
   Use the recorded roles. Keep the failed check.
3. Match the Markdown to the guide below. Each completion audit binds its
   own request to the whole result JSON and Markdown companion.

## Locate the four bundles

Paths below are relative to the physical runs directory. Append `-repeat`
to the directory alone for the second attempt. Within either directory
extend the stem with `.request.json`, `.result.json`, `.md` and `.audit.json`.

| Original guide | Directory | Stem | Original parent limit per child |
| --- | --- | --- | ---: |
| [Matrix](p69-confirmation-matrix.md#actual-publicationreadback-protocol) | `p69-confirmation-matrix` | `confirmation-matrix` | 180 s |
| [Resource inventory](p610-resource-inventory.md#actual-complete-local-acceptance) | `p610-resource-inventory` | `resource-inventory` | 120 s |
| [Retention costs](p610-retention-costs.md#actual-complete-acceptance) | `p610-retention-costs` | `retention-costs` | 180 s |
| [Confirmation report](p611-confirmation-report.md#actual-complete-publication-and-repetition) | `p611-confirmation-report` | `confirmation-report` | 180 s |

These families occupy 43 registered paths. The lookup checks 24 of them,
eight requests, eight results and eight audits. The other 19 have separate roles. Original guides pin the eight Markdown companions separately.

## Read the worker clock

`derivative_validation_elapsed_seconds` is the publishing worker's saved
observation. The [writer](../src/infra/continual_confirmation_report_artifacts.py)
starts a monotonic clock before making the request and samples it after
writing and checking both report bodies. Audit publication, final binding
checks and claim cleanup come later. The supervising parent measures
the enclosing process separately.

For example, the original matrix guide records 174.4392318 child seconds
and 178.3326424 parent seconds for publication. Its independent readback
used another child. Keep all three observations separate from the CSV.
Read the original guides for process exits and scientific guards.

- The matrix used the complete report reader. The confirmation report
  used both scored readers and full cost evidence.
- Resources reconstructed the inventory from saved evidence. Its
  [four upstream process records](resources-reading.md) describe training
  and scoring. Their sampled peaks and elapsed times belong to those runs.
- Retention used the original training readers to resolve storage gaps.
  The [300 gaps](retention-reading.md) remain visible in the earlier
  inventory. Stage totals cannot establish concurrent process memory.

## What the pair establishes

Compare `protocol_id`, `source_map_sha256` and `validation_scope` within each
pair. The lookup checks completion, request identity, sealed input
declarations and output identities. Requests differ in start time
and destination suffix. Their other declarations and command prefix agree.
Audits differ only in request identity and elapsed time. Each pair retains
identical result JSON and identical Markdown. Repetition adds no seeds.

The [presentation inventory](presentation-evidence-routes.md#reports-derived-from-earlier-publications)
marks these families Partial. File receipts grant no new measurements,
readback, role access, release or hypothesis decision. Upstream machine
assertions cannot identify the enclosing report's environment.

Keep the [earlier corrections](derived-report-exceptions.md#corrections-that-did-not-repeat-an-experiment)
for matrix command quoting, retention argument order and the resource
checkout reconciliation. The separate [outcome timeout](derived-report-exceptions.md)
left a completed audit beside a partial publication. Its terminal counts
remain unknown. A saved completion alone cannot certify process exit,
marker cleanup or acceptance.

## Export a local index

Set `$runs` to the stable parent of all eight directories and `$new` to
a fresh leaf under an existing disjoint parent. Use absolute physical
paths on D: on Windows. Avoid links, junctions and `..`. For an approved
export under project resource controls use the checkout root.

```powershell
python -B -m scripts.export_report_receipts --runs-dir "$runs" --output-dir "$new"
```

Two passes check 32 files each, up to 100 MiB per pass and 18 MiB per file.
Only requests and audits enter memory in full, up to 32 KiB each.
Report JSON and Markdown stream directly into the digest check.
The second pass follows both UTF-8 LF tables.

Require exit zero and the final `manifest.json`. Check
`historical-report-receipts-v1`, Python version and each named input and
output by byte count and SHA-256. Limits are 32 KiB for `receipts.csv`,
16 KiB for `index.md` and 32 KiB for the manifest. Refusals exit 2.
Preserve partial attempts. Every attempt needs a new directory.

## Verified report receipts
