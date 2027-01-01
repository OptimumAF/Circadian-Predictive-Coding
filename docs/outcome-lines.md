# Find the same outcome in both saved cost reports

Find the **family, seed and arm** in `rows.csv` using the inclusive cell
ranges below. Each of 560 cells points to a compute line and a storage
line in **both** versions of `outcome-costs.md`. Each repeat uses its original's addresses.

## Trace a missing retention ratio

Choose the schedule family, seed 233 and arm `pc_12_no_sleep`. The
[work index](cost-index.md) starts this arm at cell 210 with stride 11.
Seed 233 is sixth, so its zero-based position is five. The cell is
`210 + 5 × 11 = 265`. In the original CSV add two for the header and
one-based numbering. After sorting, search by `cell_index` instead.

1. Find cell 265 in `rows.csv` and confirm all three labels. Start at
   `compute_pure_line` in the earlier Markdown. Check the same cell at
   `compute_v2_line` in the later Markdown. Check its first six fields.
2. Follow `storage_pure_line` and `storage_v2_line` to the memory and
   capacity tables. Their first six fields match the compute view.
   Both tables keep `null (zero_a_after_a)`. A accuracy after A was zero.
   Keep both A endpoints. All 560 original cells completed.
3. Parent seed 373, `pc_13_off`, gives **503** from `487 + 2 × 8`.
   Keep [both ratios](intervals-reading.md) undefined.

## Check a saved line

Use raw UTF-8 bytes. Physical lines start at one and include blank lines.
Soft wraps add no lines. Offsets count from byte **zero** of their
own file. Each length includes the opening pipe, original escapes,
final pipe and **one terminating LF**. Preserve LF on Windows.

Take bytes from `offset` through `offset + length - 1`, inclusive.
Compare the SHA-256 of that slice across versions **within a table**.
In this 18-column CSV, `compute_pure_sha256` covers both compute lines and
`storage_pure_sha256` covers both storage lines. Adjacent data rows within
a family begin at the previous offset plus length. Only use addresses with
the matching whole-file identity below.

## How the versions fit

The [pure view](p610-outcome-cost-presentation.md#actual-complete-saved-input-repetition)
joins saved confirmation, inventory and storage evidence. The
[figures](historical-outcome-figures.md) read this body. The
[later edition](p610-outcome-cost-presentation.md#complete-publication-boundary)
retains the original `validation_scope` and adds `provenance` covering
its whole-reader evidence. The lookup uses saved files alone.

| Version | JSON bytes | Markdown bytes | Files per directory |
| --- | ---: | ---: | --- |
| Pure | 39,777,631 | 218,959 | Result and Markdown |
| v2 | 39,956,601 | 397,929 | Result, Markdown, request and audit |

Compare repeats within version. Check both v2 request/audit links, input
seals and output identities. In both formats the exact top-level
`provenance` entry with trailing comma and LF adds **178,970 bytes**.
Removing only these bytes must restore each pure length and SHA-256.
Match the addition across formats and against both receipts. The complete
versions have distinct identities.

- **Pure JSON** `73f5892ef7d152a9a1ada89d59f877483e720026ca160a7afb146c53f4a7f4e8`
- **Pure Markdown** `4df6122951de6982976a74fa10ba7589fc6b967225fe4e413032cdde4dff1d9d`
- **v2 JSON** `5ba4d44772838113a244807b2033e8e24ef3a77ec8fe74bb967b795f7f1d4bfd`
- **v2 Markdown** `9173df3cd6d0921baf699c890d03f88ca61ad46c44ebe6aa0468b7a3b51b4d12`

## Read the limits with the row

Signed forgetting subtracts A after B from A after A. Negative values
can mean improvement. Keep all 241 negative cell metrics and 239 retention
ratios above one. Across all 116 [primary comparisons](p611-confirmation-report.md),
every available simultaneous interval includes zero. Eleven have no
eligible interval. Keep left minus right across all ten seeds per family.
Gating and replay share source seeds. Repeats add no seeds. The original
Bonferroni comparison leaves H1–H4 unresolved.

[Recorded work](resources-reading.md) includes 46 rejected replay steps in
15,210 updates. Guard calls and latent loops have different units. Separate
[owned arrays](retention-reading.md), shared FIFO, copies, process RSS and
named checkpoints. Per-arm duration, guard time and peak RSS stay unknown.

## Exclude the failed publication

The [earlier attempt](derived-report-exceptions.md) wrote an audit at
232.5041207 seconds. The supervisor killed and reaped the child at
240.0129469 seconds with its claim still present. Terminal counts remain
unknown. Preserve all five partial parts and eleven snapshots. Reject every
path from that attempt even if a result digest matches. The
[original audit](p610-original-acceptance-audit.md) covers two later
publications and two independent readbacks under the same 240-second cap.
Retain the earlier helper mismatch and type-check failures.

## Export a local lookup

Use `p610-outcome-cost-pure`, `p610-outcome-costs-v2` and their `-repeat`
siblings under `$runs`. Each holds `outcome-costs.result.json` and
`outcome-costs.md`. Both v2 directories add `outcome-costs.request.json`
and `outcome-costs.audit.json`. Set `$new` to a fresh leaf under an existing
disjoint parent. Use physical absolute paths on D: on Windows. Avoid links
and `..`. The approved command from the physical checkout root is

```powershell
python -B -m scripts.export_outcome_lines --runs-dir "$runs" --output-dir "$new"
```

Two passes check all 12 inputs, up to 160 MiB per pass and 40 MiB per file.
The lookup retains one v2 body pair and the four request and audit files.
The second pass follows `rows.csv` (192 KiB cap) and `index.md` (32 KiB).
Require success and `manifest.json` last (16 KiB). Verify
`p610-outcome-lines-v1`, Python version and 12 inputs and two outputs by
name, byte count and SHA-256.

Ordinary refusals exit 2. Preserve partial outputs. Use fresh destinations.
Keep roles sealed. This lookup performs no regeneration or scoring.

## Verified lookup

The two passes covered 161,368,904 bytes each across 12 files. An
independent readback matched every compute and storage address, the six
family ranges and both missing ratios. The provenance addition accounts
for 178,970 bytes. This comparison leaves the five timeout records
separate.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `rows.csv` | 124,783 | `3b96144ec328acaeebdc5c6ca649b77d1241a23cdf328f118331ffaf02a14bc0` |
| `index.md` | 1,240 | `8e78552ddadf8e60d4fee07412051eb51e122bd6564aede1a7f4338d8b791240` |
| `manifest.json` | 2,017 | `b2e5855f2a366ba1ca8803dcfa8d3813a31881b03d435fdfc6c65e9f37ff008e` |

## Verified outcome line index

### Compute and storage by family

Cell indices are zero-based. Physical lines are one-based. All ranges include
both endpoints. Each cell has a compute row and a storage row in each document.
Read each document at its own zero-based byte offset in rows.csv.

Lengths count bytes including LF. Each pure SHA-256 covers the identical
line in both documents, including LF. The added provenance shifts addresses
in v2. The timeout remains a failed attempt. Repeats add no independent seeds.

The two undefined retention ratios retain their reasons. Original uncertainty
and eligibility limits still apply. Per-arm time and peak RSS remain unmeasured.

| Family | Cells | Compute pure | Compute v2 | Storage pure | Storage v2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| gating | 0–29 | 1750–1779 | 4655–4684 | 1787–1816 | 4692–4721 |
| replay | 30–109 | 1822–1901 | 4727–4806 | 1909–1988 | 4814–4893 |
| sleep | 110–199 | 1994–2083 | 4899–4988 | 2091–2180 | 4996–5085 |
| schedule | 200–309 | 2186–2295 | 5091–5200 | 2303–2412 | 5208–5317 |
| combined | 310–479 | 2418–2587 | 5323–5492 | 2595–2764 | 5500–5669 |
| parent | 480–559 | 2770–2849 | 5675–5754 | 2857–2936 | 5762–5841 |
