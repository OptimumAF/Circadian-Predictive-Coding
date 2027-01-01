# Find a primary finding in the original Markdown

Choose one of **58 ordered comparisons** below. Its two `lines.csv` entries
locate the printed statements and their metrics in the [P6.11 report](p611-confirmation-report.md)
inside either P6.12a `findings.md`. Keep all four source files private.

## Trace the replay example

Take pair 1, replay's `backprop_on` minus `backprop_off`. **Pair** counts
from zero across the report. **Contrast** resets to zero within each family.
Both zero-based rows match the statement positions in the
[hypothesis crosswalk](hypothesis-crosswalk.md).

| CSV data row | Metric | Original report pointer | Classification |
| ---: | --- | --- | --- |
| 2 | Final mean task accuracy | `/analysis/families/1/contrasts/0/metrics/3` | `interval_ineligible` |
| 3 | Signed forgetting on A | `/analysis/families/1/contrasts/0/metrics/4` | `unresolved_zero_included` |

1. Add two to the row for the original CSV line, including the header.
   Check `statement_id` in family/left/right/metric order.
   For row 2 expect `replay/backprop_on/backprop_off/final_mean_task_accuracy`.
2. Find `line` in either saved Markdown file. Count physical lines from
   one, including empty lines. Soft wrapping in a viewer adds no lines.
   Check direction, mean, seed counts, sample SD, SE, simultaneous bounds,
   eligibility, classification and A/A, A/B, B/B differences in order.
3. Resolve `source_pointer` from the **appendix root**. In the companion
   findings JSON start at `/original_report` before following that pointer.
   For row 2 compare `/primary_statements/2`. Metric positions
   0–2 within the contrast hold the three secondary endpoints. Positions
   3 and 4 hold accuracy and forgetting. Check all ten observations in
   [seed order](../src/app/historical_finding_statements.py).

## Check the exact saved range

`offset` counts UTF-8 bytes from zero in the original `findings.md`.
`length` counts the entire table row including its final LF. A half-open
slice starts at `offset` and stops at `offset + length`. Compare its SHA-256
with `sha256`. A text editor that translates newlines changes the address.

The manifest's `appendix` uses the same fields. Its first byte is the
opening JSON brace after the opening fence. Its last byte is the LF after
the final brace. The closing fence and LF occupy the last four bytes.
The published lengths give these positions.

```text
appendix offset = 7,573,427 - 4 - 7,537,678 = 35,745
exclusive stop  = 35,745 + 7,537,678 = 7,573,423
```

The exact 7,537,678-byte slice must have SHA-256
`363ed97dba808281d13224526b4b36614ae452188cade256992b530b6ab03088`.
The [paired JSON reader](../src/app/historical_findings.py) checks the same
identity using sorted two-space ASCII JSON and a terminal LF. The export
checks both literal appendices and all 116 rows against the declarations.

## Distinguish zero from a missing bound

**All 105 available simultaneous intervals include zero.** The remaining
eleven have zero mean and SD. The `zero_observed_variance` rule withholds
bounds at sample SD ≤ `1e-12`. Replay accuracy retains ten seeds. Its `None`
means both limits are unavailable. Keep `None`. A marginal interval cannot
fill the gap or establish a tie.
The [simultaneous analysis](intervals-reading.md) retains all 116 statements,
including inactive controls, in the Bonferroni family.

Differences use left minus right within seed. Higher final mean accuracy
favors the left arm. Lower forgetting may reflect a weaker initial A score.
Inspect A after A and A after B together. Repeated publications add no
replication. H1–H4 overlap and remain unresolved in these settings.
Two null retention ratios preserve zero denominators in the appendix.

## Keep the decisions in order

The [primary audit](p612-confirmation-findings.md) accepted P6.12a. Each
saved-input operation met its 120-second limit. The
[register](published-experiment-register.md) counts eleven historical paths.
They cover two JSON results, two distinct operation records and seven
receipts. The guide pins the two Markdown files separately.
This four-file check cannot reassess the operations, scientific guards,
acceptance audit, handoff or source environment.

Preserve the report's original pending text. The
[later audit](p612-current-findings-publication.md#complete-acceptance-evidence)
accepted the broader publication in its own scope. The
[timeout, failed synthesis and missed observer counts](findings-publication-links.md#follow-the-acceptance-decisions)
remain recorded. The [archive refusal](findings-locator.md) involved the
separate complete synthesis. Keep roles sealed.
This lookup grants no training, scoring or official reader authority.

## Export the lookup

Set `$runs` to the physical parent of `p612-confirmation-findings-pure`
and `p612-confirmation-findings-repeat-pure`. Both hold the
[same pair](p612-confirmation-findings.md#actual-complete-saved-input-derivations).

| Name | Bytes each | SHA-256 |
| --- | ---: | --- |
| `findings.result.json` | 9,069,422 | `89de3237ac7deb6ca443d3e2f9a19038331f322ab3659763e785b4dabdecad95` |
| `findings.md` | 7,573,427 | `db66ee6209fe11b5904f6574c8c4199006b3006e41fdbb37de1cfd77bc94c5b1` |

Choose a fresh `$new` under an existing parent disjoint from the runs tree.
Use absolute physical paths on D: on Windows. Keep both trees stable.
Avoid `..`, hard-linked inputs and junctions. For an authorized export under
the project resource policy, the entry point from the physical checkout is

```powershell
python -B -m scripts.export_primary_lines --runs-dir "$runs" --output-dir "$new"
```

Both passes check all four identities. Require exit zero, `lines.csv` up to
96 KiB, `index.md` up to 32 KiB and `manifest.json` up to 16 KiB written last.
Check schema `p612-primary-lines-v1`, `python`, the four `inputs` and both
`outputs` by relative name, `bytes` and `sha256`. Ordinary refusals exit 2.
Preserve partial files and errors. Keep occupied paths intact.

## Verified primary line index
