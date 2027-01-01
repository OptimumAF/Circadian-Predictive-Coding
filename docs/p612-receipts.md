# Trace six saved P6.12 operations

Follow one attempt through validation, acceptance and handoff. This lookup
reads **33 supporting records**. Both passes use the six registered result
identities without opening those files.

## Follow one repeat

In `receipts.csv` choose `derived-development-findings` and `repeat`.
In the [190-path inventory](derived-reports.md#family-inventory) use the
`row` field of `paths.csv`. Positions start at zero. Add two for a line
number in the original file, including the header.

1. Look up **96**. The record describes the repeat operation. Compare its
   `sha256` with `operation_sha256`. Resolve its recorded output to **97**.
   For b1 check `audit.identity` against `result_sha256`. Compare the saved
   digest and any declared byte count in their original fields. For b2a
   follow `whole_output_identity`. For P6.12a use `result_identity`.
2. Follow **89** to the joint validation. Match the original operation at
   **102** and its output pin **103**. Register order puts
   the repeat first here. The new CSV shows the original first.
3. Read acceptance at **94** under the unchanged b1 criteria. Handoff **91**
   records subsequent preservation within that scope. Both rows share
   validation, acceptance and handoff. Reuse adds no independent evidence.

Operation digests differ within a pair. Result pins match.
The receipts describe repeated output. Whether a primary result still
exists or matches its recorded identity requires separate evidence.

## Separate the three historical claims

| Stage and original record | Saved claim | Limit |
| --- | --- | --- |
| [P6.12a findings](p612-confirmation-findings.md) | 58 ordered comparisons, two primary statements each | All 105 available simultaneous intervals include zero. Eleven statements lack bounds. |
| [P6.12b1 development](p612-development-findings.md) | Six fixed pilots, 168 cells and 174 ordered pairs | Outer-selection scores. Gating and replay share three seeds. Repeats add none. |
| [P6.12b2a activity](p612-confirmation-activity.md) | 560 cells, 3,650 decisions and 60 replay offers | The schedule controller covers three arms. Individual replay commits remain unknown. |

For results use the separate [hypothesis guide](hypothesis-crosswalk.md),
[development ledger](development-ledger-view.md) and [activity view](activity-view.md).
Their earlier exports each checked a complete pair. These links
cannot reopen scoring, infer a worker environment from nested upstream
records, authorize a new study or settle H1–H4.

### Read the worker time

`worker_seconds` preserves the recorded child duration in seconds. The field
names and original hard limits vary by stage.

| Stage | Saved operation field | Child limit | Parent time, original / repeat |
| --- | --- | ---: | ---: |
| a | `elapsed_seconds` | 120 s | 4.845 / 4.757 s |
| b1 | `validation_elapsed_seconds` | 120 s | 6.633 / 6.622 s |
| b2a | `worker_elapsed_seconds` | 180 s | 8.128 / 8.079 s |

The guides report the parent times above, rounded here to milliseconds.
The first P6.12a worker used about 4.727 s inside the parent's 4.845 s.
Adding them double counts that worker. Check each child against its
own recorded budget within the cap. Training cost has a different scope.

The guides report zero across 24 scientific guards per child.
Treat these as historical observations. A digest cannot reconstruct process history.

## Account for the other 18 records

Six operations, three validations, three criterion audits and three handoffs
account for 15 of the 33 support paths. Use the remaining 18 to trace
prospective freezes, focused and related checks, static gates and the earlier
[failures](derived-report-exceptions.md#p612-source-and-fixture-failures).

| Family | Supporting positions in `paths.csv` outside the six rows |
| --- | --- |
| Confirmation findings | 80 new, 83 related, 86 source, 87 static |
| Development findings | 90 earlier configuration, 92/93 new, 95 related, 98/99 source, 100/101 static |
| Confirmation activity | 67 new, 69 related, 72/73 failed preflights, 74 source, 75 static |

Development's first fixture at 93 expected permanent source pins too early.
Its static gate at 101 found seven fixture type errors. Corrected gates
92 and 100 pair with freeze 98. Keep earlier freeze 99 as preserved history.
Only v2 supplies the linked freeze.
Only the earlier configuration at 90 from the nine original snapshots belongs
to this lookup. A digest under a different key cannot replace failure evidence.

Activity's incorrect test path at 73 and missing matrix dependencies at 72
stopped before fixtures or derivation. Row 74 records the corrected freeze
including the original matrix source map. Keep all four failures.

The [earlier timeout](derived-report-exceptions.md) left terminal counters
unknown. The [separate archive refusal](findings-locator.md) for hard links
still stands. This receipt check excludes both later publication families and
their Markdown. Each stage keeps its own historical acceptance scope.

## Export a local lookup

Set `$runs` to the physical parent of the support paths. Strip
only `artifacts/runs/` from each register name. Preserve the nested
development snapshot directory. Keep the runs tree stable and private.
Use a fresh `$new` under an existing parent outside it. Use absolute
physical paths on D: on Windows. Avoid links, junctions and `..`.
For approved use apply project resource controls at the checkout root.

```powershell
python -B -m scripts.export_p612_receipts --runs-dir "$runs" --output-dir "$new"
```

Each pass checks **659,236 bytes**. The second follows `receipts.csv`
(32 KiB cap) and `index.md` (16 KiB). Require exit zero and the final
`manifest.json` (32 KiB). Check schema `p612-operation-receipts-v1`, `python`
and both `outputs` by name, `bytes` and `sha256`. Match the 33 `inputs`
to the support identities. Keep six `result_pins` separate. Preserve
partial files. Ordinary refusals exit 2. Retry in a fresh directory.

## Verified support records

The two passes each checked 659,236 bytes across 33 records. A separate
readback matched the six rows, three shared review chains and four
preserved failures. Result identities came from the register. The
original result checks and their separate limits still apply.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `receipts.csv` | 1,334 | `98ca0b88b09549e6806dcb080c6cc2fc6e9ba84c287d620af0ea7e3c452d3f51` |
| `index.md` | 1,189 | `b11be69a26d008f4ae5268ac1a9884194e7fc3b1e249552bb6e0342459eb7811` |
| `manifest.json` | 5,851 | `eec76b2a8be744acc951d22957a25738885e8eb68792201b9848c584a9678444` |

## Verified operation receipts

### From operation to handoff

Use the zero-based row numbers in the 190-entry `paths.csv` register.
Each pair shares its validation, acceptance and handoff records.
The six result files stayed unopened. Their SHA-256 values identify
registered outputs. Matching repeats add no independent seeds.

| Family | Attempt | Operation | Result | Validation | Acceptance | Handoff | Worker (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| derived-confirmation-findings | original | 82 | 81 | 88 | 78 | 79 | 4.720100799997454 |
| derived-confirmation-findings | repeat | 85 | 84 | 88 | 78 | 79 | 4.632359900002484 |
| derived-development-findings | original | 102 | 103 | 89 | 94 | 91 | 6.517757899986464 |
| derived-development-findings | repeat | 96 | 97 | 89 | 94 | 91 | 6.508771300010267 |
| derived-confirmation-activity | original | 76 | 77 | 65 | 68 | 66 | 8.002418600008241 |
| derived-confirmation-activity | repeat | 70 | 71 | 65 | 68 | 66 | 7.951370299997507 |

Worker seconds cover the saved derivation. Parent times and original
training costs have different scopes. The failed development and activity
checks remain separate, as does the earlier outcome-cost timeout.
