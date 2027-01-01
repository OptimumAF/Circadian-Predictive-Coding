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

## Verified export

Each pass checked 98,629,759 bytes in 32 files. A separate readback
checked all 16 requests and audits against the public identities and
matched the eight operations to four result pairs.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `receipts.csv` | 4,339 | `035a080715501a6133ab4b7c7fddc51ee1ad5cb134af5062796baf5b45e82290` |
| `index.md` | 3,231 | `4293bddce6a846c1fb1e94cd925a884f25b0551a557723cad190833fb86b91d9` |
| `manifest.json` | 5,101 | `e4483748473d6dd1f3a8dca97ba40cd43be839f019ae55db5265049e05817b1e` |

## Verified report receipts

### Worker receipts

Rows count from zero in `receipts.csv`, excluding its header. Match the
family and attempt before comparing the request and audit digests.
Each repeat has its own request and completion record.

| Row | Family | Attempt | Derivative validation (s) | Request bytes | Audit bytes |
| ---: | --- | --- | ---: | ---: | ---: |
| 0 | derived-matrix | original | 172.086839399999 | 18704 | 5985 |
| 1 | derived-matrix | repeat | 171.70273859999725 | 18711 | 5987 |
| 2 | derived-resources | original | 22.74924770000507 | 19405 | 6434 |
| 3 | derived-resources | repeat | 22.415966100001242 | 19412 | 6435 |
| 4 | derived-retention-costs | original | 71.03298239999276 | 22157 | 8883 |
| 5 | derived-retention-costs | repeat | 70.8079485000053 | 22164 | 8882 |
| 6 | derived-confirmation-report | original | 160.6066545000067 | 26104 | 4474 |
| 7 | derived-confirmation-report | repeat | 160.64684200000193 | 26111 | 4475 |

Each audit records derivative validation time in seconds. Its clock
starts before the worker creates the request. It includes report
publication through the JSON and Markdown writes. The worker records
the time before writing the audit and checking final file bindings.

Keep independent readback times and parent wall times separate.
Training and scoring took place earlier. Per-arm elapsed time, peak
RSS and isolated guard duration remain unmeasured.

### Matching report bytes

The original and repeat have matching byte counts and SHA-256 digests
for both public outputs within each family. Compare the JSON and
Markdown identities separately. Repeats add no independent seeds.

| Family | Original row | Repeat row | JSON bytes | Markdown bytes | Result SHA-256 | Markdown SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| derived-matrix | 0 | 1 | 1973394 | 749183 | `a1e968677a7ff98ee0c8b43b3ed3945aef34547d3f7c835edccc9f564d06a086` | `8acd86ca2566b3b40e55fa5aa9bd30944162a720f6950e6a56472e03c3f742a0` |
| derived-resources | 2 | 3 | 15490091 | 2359993 | `46b923ad046a2c980f60a6d2d6fc16f9415c7cfe1787893c2078c2263091821f` | `acaab45960dd448def9568a13aaa9a68d7000904973e50e9db771346e8b5b48b` |
| derived-retention-costs | 4 | 5 | 17804510 | 329301 | `3338c308a36425a82716e831bd276c46f6d2a2936d27afaec4930c239d04b970` | `cc9ba656aba1f3166e6ffd7c13092f41a84ca25add927036b9c199156cac5afb` |
| derived-confirmation-report | 6 | 7 | 7537678 | 2958568 | `363ed97dba808281d13224526b4b36614ae452188cade256992b530b6ab03088` | `c989df16853868e910bf99303470927d17c6f01ed86e5dd004d35692bf03fddc` |

The resource inventory reconstructed saved records. Its receipt
establishes no new measurements. Each scope in the CSV belongs to
the original publication. A byte check grants no new reader authority.

The matrix leaves B after A unmeasured. A zero starting score made
two retention ratios undefined. Checkpoint storage and sampled RSS
have different scopes. Eleven primary statements had no eligible
interval. No new scientific conclusions follow from equal bytes.

Keep earlier failed checks and the separate outcome-cost timeout
on record. These receipts cannot establish their terminal counters.
The original publication and independent readback gates retain their
separate authority.
