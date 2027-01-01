# Find the recorded work behind a paired difference

Start with the **family, left arm and right arm** in the index below.
The **Rows** column gives the ten observations to look up in `pairs.csv`.
One row connects a saved difference to both arms' optimizer work.
The same arm can appear in several comparisons.

## Follow a replay comparison

Find `replay`, `backprop_on`, `backprop_off`, in that order. Select seed
`101` in the indicated range. Expect `left_cell_index=31` and
`right_cell_index=30` in the [cost index](cost-index.md). The accuracy limits
are absent for this comparison even though it has all ten observations.
Keep the paid work on both sides.

1. **Pair** and **Rows** start at zero. Both ends of the row range count.
   Add two to `row` for the original CSV line because line one is the header.
   After sorting, search by the saved `row` field.
2. In `costs.csv`, find each side by its own `cell_index`. Verify family,
   seed and arm together. That file groups arms by seed. The paired lookup
   groups seeds by comparison. A shared row position cannot join the files.
3. In [`intervals.json`](intervals-view.md), match `families[].name`, then
   the ordered `left` and `right` in `contrasts`. For each metric locate the
   seed under `summary.observations`. Compare its saved value to the
   corresponding `difference_*` column. Read retention separately under each
   arm's `metrics`. Preserve signed zeros and small differences.

The six families follow gating, replay, sleep, schedule, combined and parent
in that order. Each of the **58 ordered pairs** uses its ten declared seeds.
The 580 rows reference 560 underlying arm cells. Gating and replay share
ten seed labels, leaving 50 distinct source seeds across 60 family/seed
groups. The [confirmation design](p611-confirmation-analysis.md) keeps
families separate. Repeats add no independent observations.

## Read the signs and the empty fields

All five `difference_*` fields use **left minus right** in accuracy units.
The endpoints use fractions. Forgetting and paired differences can be negative.
Positive final mean accuracy favors the left arm. Signed forgetting measures
A after A minus A after B. A negative difference can reflect less loss on
the left or a weaker starting score. Check both A endpoints before drawing
a retention conclusion. Keep inactive arms, ties and losses.

**All 105 available simultaneous intervals include zero.** The index prints
one set of limits per contrast. The CSV repeats the same bounds on each of
its ten seed rows. The 95% simultaneous limits describe uncertainty in the
paired means. The [planning record](precision-reading.md) still lacks a
variance-based seed-count justification before release.
The [original two-sided rule](intervals-reading.md) covers all 116 primary
statements using Bonferroni adjustment and nine degrees of freedom. Keep
unclipped bounds. Small discrete samples can give poor coverage under the
approximate normality assumption. Neither superiority nor equivalence follows.

- `estimated` carries both limits. The eleven statements with
  `zero_observed_variance` retain blank bounds. The original rule withholds
  intervals at sample SD at most `1e-12`. A blank cannot stand for zero.
- A blank arm retention ratio beside `zero_a_after_a` marks division by zero.
  The [original report](p611-confirmation-report.md) identifies schedule seed
  233 on `pc_12_no_sleep` and parent seed 373 on `pc_13_off`. Keep the saved
  endpoints and each blank wherever the arm occurs. A defined ratio leaves
  its reason blank. Retention remains descriptive.

## Count the work once

For each side, executed updates include wake, applied replay and rejected
replay that ran before rollback. A rejected attempt can consume several
updates. Restoring weights does not refund them. Reused cells repeat their
recorded counts. Summing the pair table would charge many cells repeatedly.

The [resource inventory](resources-view.md) groups work once per context.
Its [process records](resources-reading.md) separate training and scoring,
each with an original and a repeat. Worker time sits inside the parent
interval. The 5 ms RSS samples can miss peaks. Keep each process record
separate. Per-arm duration, RSS and FLOPs remain unknown. Guard calls,
capacity and inference loops can differ even at equal update counts.
These columns cannot support a cost-adjusted ranking.

## Check the four inputs

Use the two public exports in the [interval guide](intervals-view.md)
and the [arm lookup](cost-index.md). The [file checker](../scripts/paired_cost_files.py)
uses four fixed relative paths under `$root`. It checks both manifests and
their recorded output entries without opening other listed files.

| Relative path | Bytes | SHA-256 |
| --- | ---: | --- |
| `pdf/p611-intervals-1052/manifest.json` | 1,255 | `65c3193f8e8e5ce422cd222982734cb4d7218e71b583f0bdc57a3d8556ec4730` |
| `pdf/p611-intervals-1052/intervals.json` | 654,082 | `42f6945b8f9bf4652bf8a97e808898ec55d90eede180b5deafb2905444e703bb` |
| `p611-cost-index-1059/manifest.json` | 424 | `730fe89f36a645a4d7dfc68a6847e0d093762cbeefa0634b3bd27d483c502e0e` |
| `p611-cost-index-1059/costs.csv` | 32,922 | `24a491209a16c122b87cc545911f38421890d8e11c9180ba7650af60e40c0c31` |

The original [outcome publication](p610-outcome-cost-presentation.md)
preserves its first timeout and occupied partial output. The first
[interval SVG export](intervals-view.md#verified-export) stopped on an
alternate background color. The corrected export retained its display font
warnings. This lookup uses the accepted JSON and cost CSV. It changes no
original result, precision decision or [hypothesis](p612-complete-findings.md).

## Export to a fresh directory

From the checkout root set `$root` to the physical parent of the two export
directories. Choose a fresh leaf `$new` under an existing parent outside
that tree. Use absolute disjoint paths on physical drive D on Windows.
Keep the trees stable. Avoid `..`, junctions, symbolic links and hard links.

```powershell
python -B -m scripts.export_paired_costs --output-root "$root" --output-dir "$new"
```

Require a successful exit. The command checks the four files again after
writing `pairs.csv` and `index.md`. It writes `manifest.json` last.
Check schema `p611-paired-costs-v1`, the Python version, all four `inputs`
and the two `outputs` against each file's byte count and SHA-256. Limits
are 512 KiB for the CSV, 32 KiB for Markdown and 16 KiB for the manifest.
Ordinary refusals exit 2. Preserve any partial files and errors. Existing
destinations stay occupied. A new attempt needs a separate fresh directory.

## Verified pair index
