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

## Verified export

On January 1, 2027 the exporter at `f3247a56` matched both original
JSON files and both Markdown companions twice. A separate readback
of the first pair and the public tables verified all 116 source pointers,
classifications and lines, the 58 contrasts and the complete 7,537,678-byte
appendix. It begins at byte 35,745 on line 151. Four hypotheses remain
unresolved. The operation and acceptance records have separate scopes.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `lines.csv` | 23,519 | `e7eb92624a949484d0e0ac88a3c0d5504d56389b96140c5a2d7beace0510b129` |
| `index.md` | 8,288 | `fdc91288a71f9c08c5edcee20951dc756d35e1bad8c468b61331cb1a86a9abdb` |
| `manifest.json` | 1,007 | `005a1d01749a7ea72888bf088204e81f7646d8780f02e167e1190179d884a4ea` |

## Verified primary line index

### Primary statement locations

Pair and CSV row positions start at zero. Contrast restarts at zero in
each family. Line numbers start at one in the original `findings.md`.
Count byte offsets from zero. Each length and SHA-256 covers the whole
UTF-8 table line including its final LF. Resolve each `source_pointer`
from the embedded `original_report`.

Read left minus right. Higher final mean accuracy and lower signed
forgetting on A favor the left arm for those respective measures.
A weaker initial A score can also reduce forgetting.

The 105 `unresolved_zero_included` intervals include zero. The other 11
statements carry `interval_ineligible` because the observed differences
had zero variance. Neither label establishes equivalence. H1–H4 remain
unresolved. Repeats add no seeds. The original access limits still apply.

| Pair | Family | Contrast | Left | Right | Accuracy row | Accuracy line | Accuracy class | Forgetting row | Forgetting line | Forgetting class |
| ---: | --- | ---: | --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| 0 | gating | 0 | chemical_gating | neutral_circadian | 0 | 29 | unresolved_zero_included | 1 | 30 | unresolved_zero_included |
| 1 | replay | 0 | backprop_on | backprop_off | 2 | 31 | interval_ineligible | 3 | 32 | unresolved_zero_included |
| 2 | replay | 1 | pc_on | pc_off | 4 | 33 | unresolved_zero_included | 5 | 34 | unresolved_zero_included |
| 3 | replay | 2 | circadian_on | circadian_off | 6 | 35 | unresolved_zero_included | 7 | 36 | unresolved_zero_included |
| 4 | sleep | 0 | structure_only | neutral_sham | 8 | 37 | unresolved_zero_included | 9 | 38 | unresolved_zero_included |
| 5 | sleep | 1 | homeostasis_only | neutral_sham | 10 | 39 | interval_ineligible | 11 | 40 | interval_ineligible |
| 6 | sleep | 2 | gating_reset | gating_sham | 12 | 41 | unresolved_zero_included | 13 | 42 | unresolved_zero_included |
| 7 | schedule | 0 | backprop_periodic | backprop_no_sleep | 14 | 43 | unresolved_zero_included | 15 | 44 | interval_ineligible |
| 8 | schedule | 1 | backprop_adaptive | backprop_no_sleep | 16 | 45 | interval_ineligible | 17 | 46 | interval_ineligible |
| 9 | schedule | 2 | backprop_adaptive | backprop_periodic | 18 | 47 | unresolved_zero_included | 19 | 48 | interval_ineligible |
| 10 | schedule | 3 | pc_periodic | pc_no_sleep | 20 | 49 | unresolved_zero_included | 21 | 50 | unresolved_zero_included |
| 11 | schedule | 4 | pc_adaptive | pc_no_sleep | 22 | 51 | interval_ineligible | 23 | 52 | interval_ineligible |
| 12 | schedule | 5 | pc_adaptive | pc_periodic | 24 | 53 | unresolved_zero_included | 25 | 54 | unresolved_zero_included |
| 13 | schedule | 6 | neutral_periodic | neutral_no_sleep | 26 | 55 | unresolved_zero_included | 27 | 56 | unresolved_zero_included |
| 14 | schedule | 7 | neutral_adaptive | neutral_no_sleep | 28 | 57 | interval_ineligible | 29 | 58 | interval_ineligible |
| 15 | schedule | 8 | neutral_adaptive | neutral_periodic | 30 | 59 | unresolved_zero_included | 31 | 60 | unresolved_zero_included |
| 16 | combined | 0 | full | minus_replay | 32 | 61 | unresolved_zero_included | 33 | 62 | unresolved_zero_included |
| 17 | combined | 1 | full | minus_gating | 34 | 63 | unresolved_zero_included | 35 | 64 | unresolved_zero_included |
| 18 | combined | 2 | full | minus_structure | 36 | 65 | unresolved_zero_included | 37 | 66 | unresolved_zero_included |
| 19 | combined | 3 | full | minus_schedule | 38 | 67 | unresolved_zero_included | 39 | 68 | unresolved_zero_included |
| 20 | combined | 4 | full | minus_difficulty | 40 | 69 | unresolved_zero_included | 41 | 70 | unresolved_zero_included |
| 21 | combined | 5 | full | minus_homeostasis | 42 | 71 | unresolved_zero_included | 43 | 72 | unresolved_zero_included |
| 22 | combined | 6 | full | minus_reset | 44 | 73 | unresolved_zero_included | 45 | 74 | unresolved_zero_included |
| 23 | combined | 7 | full | backprop_off | 46 | 75 | unresolved_zero_included | 47 | 76 | unresolved_zero_included |
| 24 | combined | 8 | full | pc_off | 48 | 77 | unresolved_zero_included | 49 | 78 | unresolved_zero_included |
| 25 | combined | 9 | full | neutral_off | 50 | 79 | unresolved_zero_included | 51 | 80 | unresolved_zero_included |
| 26 | combined | 10 | full | backprop_full_replay | 52 | 81 | unresolved_zero_included | 53 | 82 | unresolved_zero_included |
| 27 | combined | 11 | full | pc_full_replay | 54 | 83 | unresolved_zero_included | 55 | 84 | unresolved_zero_included |
| 28 | combined | 12 | full | neutral_full_replay | 56 | 85 | unresolved_zero_included | 57 | 86 | unresolved_zero_included |
| 29 | combined | 13 | full | periodic_structure_only | 58 | 87 | unresolved_zero_included | 59 | 88 | unresolved_zero_included |
| 30 | combined | 14 | full | backprop_14_off | 60 | 89 | unresolved_zero_included | 61 | 90 | unresolved_zero_included |
| 31 | combined | 15 | full | pc_14_off | 62 | 91 | unresolved_zero_included | 63 | 92 | unresolved_zero_included |
| 32 | combined | 16 | backprop_full_replay | backprop_off | 64 | 93 | unresolved_zero_included | 65 | 94 | unresolved_zero_included |
| 33 | combined | 17 | pc_full_replay | pc_off | 66 | 95 | unresolved_zero_included | 67 | 96 | unresolved_zero_included |
| 34 | combined | 18 | neutral_full_replay | neutral_off | 68 | 97 | unresolved_zero_included | 69 | 98 | unresolved_zero_included |
| 35 | combined | 19 | backprop_14_off | backprop_off | 70 | 99 | unresolved_zero_included | 71 | 100 | unresolved_zero_included |
| 36 | combined | 20 | pc_14_off | pc_off | 72 | 101 | unresolved_zero_included | 73 | 102 | unresolved_zero_included |
| 37 | combined | 21 | periodic_structure_only | neutral_off | 74 | 103 | unresolved_zero_included | 75 | 104 | unresolved_zero_included |
| 38 | parent | 0 | usage_growth | scheduled_growth | 76 | 105 | unresolved_zero_included | 77 | 106 | unresolved_zero_included |
| 39 | parent | 1 | usage_growth | random_growth | 78 | 107 | unresolved_zero_included | 79 | 108 | unresolved_zero_included |
| 40 | parent | 2 | scheduled_growth | random_growth | 80 | 109 | unresolved_zero_included | 81 | 110 | unresolved_zero_included |
| 41 | parent | 3 | usage_growth | backprop_off | 82 | 111 | unresolved_zero_included | 83 | 112 | unresolved_zero_included |
| 42 | parent | 4 | usage_growth | pc_off | 84 | 113 | unresolved_zero_included | 85 | 114 | unresolved_zero_included |
| 43 | parent | 5 | usage_growth | neutral_off | 86 | 115 | unresolved_zero_included | 87 | 116 | unresolved_zero_included |
| 44 | parent | 6 | usage_growth | backprop_13_off | 88 | 117 | unresolved_zero_included | 89 | 118 | unresolved_zero_included |
| 45 | parent | 7 | usage_growth | pc_13_off | 90 | 119 | unresolved_zero_included | 91 | 120 | unresolved_zero_included |
| 46 | parent | 8 | scheduled_growth | backprop_off | 92 | 121 | unresolved_zero_included | 93 | 122 | unresolved_zero_included |
| 47 | parent | 9 | scheduled_growth | pc_off | 94 | 123 | unresolved_zero_included | 95 | 124 | unresolved_zero_included |
| 48 | parent | 10 | scheduled_growth | neutral_off | 96 | 125 | unresolved_zero_included | 97 | 126 | unresolved_zero_included |
| 49 | parent | 11 | scheduled_growth | backprop_13_off | 98 | 127 | unresolved_zero_included | 99 | 128 | unresolved_zero_included |
| 50 | parent | 12 | scheduled_growth | pc_13_off | 100 | 129 | unresolved_zero_included | 101 | 130 | unresolved_zero_included |
| 51 | parent | 13 | random_growth | backprop_off | 102 | 131 | unresolved_zero_included | 103 | 132 | unresolved_zero_included |
| 52 | parent | 14 | random_growth | pc_off | 104 | 133 | unresolved_zero_included | 105 | 134 | unresolved_zero_included |
| 53 | parent | 15 | random_growth | neutral_off | 106 | 135 | unresolved_zero_included | 107 | 136 | unresolved_zero_included |
| 54 | parent | 16 | random_growth | backprop_13_off | 108 | 137 | unresolved_zero_included | 109 | 138 | unresolved_zero_included |
| 55 | parent | 17 | random_growth | pc_13_off | 110 | 139 | unresolved_zero_included | 111 | 140 | unresolved_zero_included |
| 56 | parent | 18 | backprop_13_off | backprop_off | 112 | 141 | unresolved_zero_included | 113 | 142 | unresolved_zero_included |
| 57 | parent | 19 | pc_13_off | pc_off | 114 | 143 | unresolved_zero_included | 115 | 144 | unresolved_zero_included |
