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
The 580 rows use 470 of the 560 underlying arm cells. Gating and replay share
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

## Verified export

The [January 1 readback](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1094)
matched all 30 fields on 580 rows and the 58 index entries below to the
four pinned public inputs. The [contrast list](hypothesis-crosswalk.md)
uses 47 distinct family and arm combinations, with ten seeds apiece.
Only the parent null appears in these contrasts. On seed 373 the same
`pc_13_off` cell appears on the right of pairs 45, 50 and 55 and on the
left of pair 57. These four blanks trace back to one observation.
Schedule arm `pc_12_no_sleep` has no contrast here. Its seed 233 null
remains in the full arm inventory.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `pairs.csv` | 145,375 | `ebf9fbe37ebf91eb806c8b0c0abb2d3253a02bfa83984a7942069cdb0474394a` |
| `index.md` | 10,743 | `c38a8e4f525d5faf80746c28cb397da95a05bfc54f63a3d7fdd34a6220b69510` |
| `manifest.json` | 801 | `0aa8c57100ed4eb23ea00be127ee1ad229f27fbbd812f418fe96c897a70ce78c` |

## Verified pair index

### Paired rows and simultaneous limits

Left minus right compares the same seed within a family. Positive final
mean accuracy differences favor the left arm. Lower signed forgetting can reflect
a weaker A starting score. Compare both A checkpoints before interpreting it.

Pair and row positions start at zero. Rows include both ends of each span
in `pairs.csv`. Use each side's cell index in `costs.csv` to check the
same family, seed and arm. Executed updates include rejected replay.
Each sampled RSS peak belongs to one process. Keep repeats separate.
Per-arm elapsed time and peak RSS remain unknown.

The published 95% simultaneous intervals use Bonferroni adjustment
across 116 primary statements. All 105 available intervals include zero.
The other 11 retain their observations and unavailable limits.
`zero_observed_variance` leaves both bounds blank. A blank retention
ratio with `zero_a_after_a` records an undefined arm value.
The limits repeat across seeds within a pair. Gating and replay share
seed labels. Keep families separate. Equivalence remains unresolved.

| Pair | Family | Left | Right | Rows | Final mean accuracy | Signed forgetting |
| ---: | --- | --- | --- | ---: | --- | --- |
| 0 | gating | chemical_gating | neutral_circadian | 0–9 | estimated [-0.04222027594893162, 0.024720275948931635] | estimated [-0.051269840917345585, 0.03126984091734558] |
| 1 | replay | backprop_on | backprop_off | 10–19 | zero_observed_variance | estimated [-0.016008726423037283, 0.011008726423037279] |
| 2 | replay | pc_on | pc_off | 20–29 | estimated [-0.03611749364366743, 0.06861749364366745] | estimated [-0.07824187172285749, 0.11824187172285747] |
| 3 | replay | circadian_on | circadian_off | 30–39 | estimated [-0.03611749364366743, 0.06861749364366745] | estimated [-0.07824187172285749, 0.11824187172285747] |
| 4 | sleep | structure_only | neutral_sham | 40–49 | estimated [-0.034726905999971386, 0.05972690599997138] | estimated [-0.0363326845253998, 0.021332684525399808] |
| 5 | sleep | homeostasis_only | neutral_sham | 50–59 | zero_observed_variance | zero_observed_variance |
| 6 | sleep | gating_reset | gating_sham | 60–69 | estimated [-0.011901805712296253, 0.024401805712296255] | estimated [-0.023011635230716383, 0.013011635230716374] |
| 7 | schedule | backprop_periodic | backprop_no_sleep | 70–79 | estimated [-0.010068810190452974, 0.010068810190452995] | zero_observed_variance |
| 8 | schedule | backprop_adaptive | backprop_no_sleep | 80–89 | zero_observed_variance | zero_observed_variance |
| 9 | schedule | backprop_adaptive | backprop_periodic | 90–99 | estimated [-0.010068810190452995, 0.010068810190452974] | zero_observed_variance |
| 10 | schedule | pc_periodic | pc_no_sleep | 100–109 | estimated [-0.006567460229336367, 0.014067460229336342] | estimated [-0.019868917960516257, 0.03986891796051621] |
| 11 | schedule | pc_adaptive | pc_no_sleep | 110–119 | zero_observed_variance | zero_observed_variance |
| 12 | schedule | pc_adaptive | pc_periodic | 120–129 | estimated [-0.014067460229336342, 0.006567460229336367] | estimated [-0.03986891796051621, 0.019868917960516257] |
| 13 | schedule | neutral_periodic | neutral_no_sleep | 130–139 | estimated [-0.006567460229336367, 0.014067460229336342] | estimated [-0.019868917960516257, 0.03986891796051621] |
| 14 | schedule | neutral_adaptive | neutral_no_sleep | 140–149 | zero_observed_variance | zero_observed_variance |
| 15 | schedule | neutral_adaptive | neutral_periodic | 150–159 | estimated [-0.014067460229336342, 0.006567460229336367] | estimated [-0.03986891796051621, 0.019868917960516257] |
| 16 | combined | full | minus_replay | 160–169 | estimated [-0.04349781208169889, 0.05349781208169887] | estimated [-0.061090052013331356, 0.14109005201333136] |
| 17 | combined | full | minus_gating | 170–179 | estimated [-0.05002272892609452, 0.030022728926094523] | estimated [-0.0491193157483918, 0.039119315748391816] |
| 18 | combined | full | minus_structure | 180–189 | estimated [-0.05301592163557753, 0.06301592163557751] | estimated [-0.054737835921032534, 0.06473783592103256] |
| 19 | combined | full | minus_schedule | 190–199 | estimated [-0.045274588712849465, 0.10277458871284949] | estimated [-0.05988217615675573, 0.1298821761567557] |
| 20 | combined | full | minus_difficulty | 200–209 | estimated [-0.0895465409228654, 0.05454654092286542] | estimated [-0.07404944973054448, 0.07904944973054451] |
| 21 | combined | full | minus_homeostasis | 210–219 | estimated [-0.06577913552450289, 0.040779135524502894] | estimated [-0.032465006793511934, 0.07746500679351193] |
| 22 | combined | full | minus_reset | 220–229 | estimated [-0.05512018746697957, 0.07762018746697953] | estimated [-0.053080442216771405, 0.06808044221677137] |
| 23 | combined | full | backprop_off | 230–239 | estimated [-0.22299448244286263, 0.11049448244286268] | estimated [-0.2527445665414363, 0.1277445665414363] |
| 24 | combined | full | pc_off | 240–249 | estimated [-0.04614108485589349, 0.04614108485589349] | estimated [-0.056339750420761, 0.07133975042076104] |
| 25 | combined | full | neutral_off | 250–259 | estimated [-0.04614108485589349, 0.04614108485589349] | estimated [-0.056339750420761, 0.07133975042076104] |
| 26 | combined | full | backprop_full_replay | 260–269 | estimated [-0.22384406992478334, 0.1138440699247834] | estimated [-0.25304699253537066, 0.12304699253537063] |
| 27 | combined | full | pc_full_replay | 270–279 | estimated [-0.06638317333395713, 0.05138317333395714] | estimated [-0.056037814499828156, 0.06103781449982816] |
| 28 | combined | full | neutral_full_replay | 280–289 | estimated [-0.06638317333395713, 0.05138317333395714] | estimated [-0.056037814499828156, 0.06103781449982816] |
| 29 | combined | full | periodic_structure_only | 290–299 | estimated [-0.19722654733910103, 0.09972654733910105] | estimated [-0.12538712534125107, 0.1453871253412511] |
| 30 | combined | full | backprop_14_off | 300–309 | estimated [-0.2370325087672647, 0.13453250876726472] | estimated [-0.22992142692406423, 0.10992142692406423] |
| 31 | combined | full | pc_14_off | 310–319 | estimated [-0.4191707036366402, 0.5341707036366402] | estimated [-0.3065643001763775, 0.27156430017637745] |
| 32 | combined | backprop_full_replay | backprop_off | 320–329 | estimated [-0.008004363211518607, 0.005504363211518615] | estimated [-0.01100872642303723, 0.016008726423037214] |
| 33 | combined | pc_full_replay | pc_off | 330–339 | estimated [-0.01951745284607458, 0.03451745284607457] | estimated [-0.022017452846074544, 0.03201745284607457] |
| 34 | combined | neutral_full_replay | neutral_off | 340–349 | estimated [-0.01951745284607458, 0.03451745284607457] | estimated [-0.022017452846074544, 0.03201745284607457] |
| 35 | combined | backprop_14_off | backprop_off | 350–359 | estimated [-0.03869668400444377, 0.0286966840044438] | estimated [-0.04951174813384265, 0.044511748133842614] |
| 36 | combined | pc_14_off | pc_off | 360–369 | estimated [-0.5165096586187227, 0.4015096586187227] | estimated [-0.2383335566112622, 0.28833355661126225] |
| 37 | combined | periodic_structure_only | neutral_off | 370–379 | estimated [-0.09056755346977899, 0.18806755346977896] | estimated [-0.15109599065340998, 0.14609599065341003] |
| 38 | parent | usage_growth | scheduled_growth | 380–389 | estimated [-0.030588511888242555, 0.07558851188824253] | estimated [-0.08915336992652259, 0.12415336992652257] |
| 39 | parent | usage_growth | random_growth | 390–399 | estimated [-0.027465006793511916, 0.08246500679351193] | estimated [-0.09048962783109649, 0.15048962783109648] |
| 40 | parent | scheduled_growth | random_growth | 400–409 | estimated [-0.025540213417600734, 0.03554021341760077] | estimated [-0.03784405095226488, 0.06284405095226488] |
| 41 | parent | usage_growth | backprop_off | 410–419 | estimated [-0.13407663462725344, 0.05907663462725344] | estimated [-0.6595598558656836, 0.3095598558656836] |
| 42 | parent | usage_growth | pc_off | 420–429 | estimated [-0.019965006793511902, 0.08996500679351192] | estimated [-0.07550734690084925, 0.10550734690084922] |
| 43 | parent | usage_growth | neutral_off | 430–439 | estimated [-0.019965006793511902, 0.08996500679351192] | estimated [-0.07550734690084925, 0.10550734690084922] |
| 44 | parent | usage_growth | backprop_13_off | 440–449 | estimated [-0.16608144661501445, 0.08608144661501443] | estimated [-0.6429703984778421, 0.27297039847784205] |
| 45 | parent | usage_growth | pc_13_off | 450–459 | estimated [-0.16018092249033944, 0.24518092249033946] | estimated [-0.7106999016320095, 0.6206999016320094] |
| 46 | parent | scheduled_growth | backprop_off | 460–469 | estimated [-0.17733512461686818, 0.05733512461686821] | estimated [-0.7214911784382707, 0.3364911784382707] |
| 47 | parent | scheduled_growth | pc_off | 470–479 | estimated [-0.022379381643263602, 0.04737938164326365] | estimated [-0.0495117481338427, 0.04451174813384267] |
| 48 | parent | scheduled_growth | neutral_off | 480–489 | estimated [-0.022379381643263602, 0.04737938164326365] | estimated [-0.0495117481338427, 0.04451174813384267] |
| 49 | parent | scheduled_growth | backprop_13_off | 490–499 | estimated [-0.20875791621460688, 0.08375791621460689] | estimated [-0.7085315947108731, 0.3035315947108731] |
| 50 | parent | scheduled_growth | pc_13_off | 500–509 | estimated [-0.20631316843407924, 0.24631316843407927] | estimated [-0.7534434420481171, 0.6284434420481171] |
| 51 | parent | random_growth | backprop_off | 510–519 | estimated [-0.18489919558013812, 0.0548991955801381] | estimated [-0.7437707337510099, 0.33377073375100996] |
| 52 | parent | random_growth | pc_off | 520–529 | estimated [-0.019517452846074528, 0.03451745284607454] | estimated [-0.060920839756569055, 0.030920839756569028] |
| 53 | parent | random_growth | neutral_off | 530–539 | estimated [-0.019517452846074528, 0.03451745284607454] | estimated [-0.060920839756569055, 0.030920839756569028] |
| 54 | parent | random_growth | backprop_13_off | 540–549 | estimated [-0.21486280758428616, 0.07986280758428616] | estimated [-0.7300666367208266, 0.3000666367208266] |
| 55 | parent | random_growth | pc_13_off | 550–559 | estimated [-0.21144751879820356, 0.24144751879820353] | estimated [-0.787541746682999, 0.6375417466829991] |
| 56 | parent | backprop_13_off | backprop_off | 560–569 | estimated [-0.033523270461432615, 0.03852327046143262] | estimated [-0.04403490569214908, 0.06403490569214909] |
| 57 | parent | pc_13_off | pc_off | 570–579 | estimated [-0.24453441986468766, 0.2295344198646877] | estimated [-0.6142946193346516, 0.7342946193346515] |
