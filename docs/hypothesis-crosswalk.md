# Which comparisons inform each confirmation hypothesis?

**All four hypotheses remain unresolved in the measured settings.** Pick a
question in the first table. Find its H label under **Context** in the second
table. Follow both IDs for the pair. The questions overlap, so adding H1–H4
counts would double count statements.

## Follow one contrast

The [primary ledger](p612-confirmation-findings.md) keeps 58 ordered pairs
and 116 primary statements. **Pair** counts from zero across the report.
**Contrast** starts at zero in each family. **Accuracy ID** and
**Forgetting ID** index the original statement list from zero. Match family,
left arm, right arm and metric to the [paired report](p611-confirmation-report.md).

The last three columns give ten-seed means of the paired **left minus right**
differences in accuracy fractions. A and B identify successive tasks.

- **Accuracy.** A positive difference favors the left arm on final mean
  accuracy. This metric weights A after B and B after B equally.
- **Forgetting.** A negative difference favors the left arm on this measure.
  Each arm's signed forgetting subtracts A after B from A after A. A weaker
  start on A leaves less room to drop. Read both A columns before attributing
  a smaller drop to better retention.

## What the labels mean

The [fixed analysis](p611-confirmation-analysis.md) uses two-sided Student t
intervals with nine degrees of freedom and Bonferroni adjustment across all
116 statements. It assumes independent source seeds and approximately normal
paired differences. Gating and replay share seeds. Repeats add no replications.

- `unresolved_zero_included` means the simultaneous interval includes zero,
  even at a boundary. All 105 eligible statements have this label.
- `interval_ineligible` means no simultaneous interval was available. The
  eleven affected statements had zero observed dispersion. For example,
  replay's `backprop_on` minus `backprop_off` has this label for accuracy
  only. Observed ties leave the population spread unknown.

Neither outcome establishes equivalence or broad rejection. Marginal intervals
and secondary measures cannot replace the primary simultaneous intervals.

## Why the contexts overlap

Sleep’s `gating_reset` versus `gating_sham` informs H1 and H3 because reset
depends on gating. Every combined row provides context for H1–H4. Removing
difficulty modulation also changes importance history. This limits attribution
to a single mechanism.

For H2, check transient capacity and growth controls as well as final width.
For H3, compare actual replay exposure and work, including rejected updates.
For H4, check which schedules triggered and which remained inactive.
The [matched controls](p67-confirmation-scope.md) and
[decision history](p612-confirmation-activity.md) explain why a shared
controller's followers supply no extra independent decisions.

The ledger’s pending flags predate the [integrated findings](p612-complete-findings.md).
The [publication audit](p612-current-findings-publication.md) retained the
failed observer check and later accepted P6.12b3, P6.12b and P6.12 within scope.
The [planning limits](p67-precision-feasibility.md) and
[confirmation gates](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/30) still apply.
No new execution proof, approval or final-role access follows.

## Reproduce the Markdown

From the checkout root, set `$runs` to the absolute physical runs directory
on D: containing `p612-confirmation-findings-pure` and
`p612-confirmation-findings-repeat-pure`. A clean checkout lacks both files.

```powershell
python -B -m scripts.confirmation_crosswalk --runs-dir "$runs"
```

The command checks both `findings.result.json` files before decoding and
again before printing to standard output. On refusal (exit 2), preserve the
inputs and diagnostic. The command writes no files.

## Verified table

The January 1, 2027 readback at `c1fa1d20` compared all 58 pairs with
the [interval export](intervals-view.md). All 116 primary classifications,
174 secondary means, four decision texts and overlapping counts matched.
The table below preserves the original language about remaining uncertainty.

## Saved decisions and paired statements

### Four primary decisions

| H | Title | Question | Status | Zero included | Ineligible | Left favorable | Left unfavorable | Remaining uncertainty |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| H1 | Plasticity control | chemical gating retention/adaptation tradeoff | unresolved | 48 | 0 | 0 | 0 | Read both A endpoints: weaker A-after-A can reduce signed forgetting without improving retention. Integrate complete treatment/activity and cost evidence. |
| H2 | Structural adaptation | accuracy/capacity or compute tradeoff against fixed and scheduled growth | unresolved | 86 | 0 | 0 | 0 | Integrate actual initial/A/B and transient capacities, growth controls and costs; a primary sign alone does not establish a capacity/compute tradeoff. |
| H3 | Consolidation | replay/homeostasis contribution beyond added exposure and updates | unresolved | 51 | 3 | 0 | 0 | Integrate matched baseline replay identities, applied/rejected exposure and homeostasis activity; additional updates are not an independent consolidation benefit. |
| H4 | Scheduling | adaptive versus periodic sleep tradeoff at the declared budget | unresolved | 54 | 8 | 0 | 0 | Integrate actual adaptive/periodic attempts, commits, inactivity and work. An inactive policy does not establish a beneficial scheduling mechanism. |

### Ordered pair crosswalk

| Pair | Family | Contrast | Left | Right | Context | Accuracy ID | Accuracy class | Forgetting ID | Forgetting class | A after A | A after B | B after B |
| ---: | --- | ---: | --- | --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: |
| 0 | gating | 0 | chemical_gating | neutral_circadian | H1 | 0 | unresolved_zero_included | 1 | unresolved_zero_included | -0.012499999999999994 | -0.002499999999999991 | -0.015 |
| 1 | replay | 0 | backprop_on | backprop_off | H3 | 2 | interval_ineligible | 3 | unresolved_zero_included | -0.0025000000000000022 | 0.0 | 0.0 |
| 2 | replay | 1 | pc_on | pc_off | H3 | 4 | unresolved_zero_included | 5 | unresolved_zero_included | 0.025 | 0.0050000000000000044 | 0.027500000000000007 |
| 3 | replay | 2 | circadian_on | circadian_off | H3 | 6 | unresolved_zero_included | 7 | unresolved_zero_included | 0.025 | 0.0050000000000000044 | 0.027500000000000007 |
| 4 | sleep | 0 | structure_only | neutral_sham | H2 | 8 | unresolved_zero_included | 9 | unresolved_zero_included | -0.0050000000000000044 | 0.002499999999999991 | 0.02250000000000001 |
| 5 | sleep | 1 | homeostasis_only | neutral_sham | H3 | 10 | interval_ineligible | 11 | interval_ineligible | 0.0 | 0.0 | 0.0 |
| 6 | sleep | 2 | gating_reset | gating_sham | H1, H3 | 12 | unresolved_zero_included | 13 | unresolved_zero_included | 0.0 | 0.0050000000000000044 | 0.007499999999999995 |
| 7 | schedule | 0 | backprop_periodic | backprop_no_sleep | H4 | 14 | unresolved_zero_included | 15 | interval_ineligible | 0.0 | 0.0 | 0.0 |
| 8 | schedule | 1 | backprop_adaptive | backprop_no_sleep | H4 | 16 | interval_ineligible | 17 | interval_ineligible | 0.0 | 0.0 | 0.0 |
| 9 | schedule | 2 | backprop_adaptive | backprop_periodic | H4 | 18 | unresolved_zero_included | 19 | interval_ineligible | 0.0 | 0.0 | 0.0 |
| 10 | schedule | 3 | pc_periodic | pc_no_sleep | H4 | 20 | unresolved_zero_included | 21 | unresolved_zero_included | 0.009999999999999976 | 0.0 | 0.007500000000000007 |
| 11 | schedule | 4 | pc_adaptive | pc_no_sleep | H4 | 22 | interval_ineligible | 23 | interval_ineligible | 0.0 | 0.0 | 0.0 |
| 12 | schedule | 5 | pc_adaptive | pc_periodic | H4 | 24 | unresolved_zero_included | 25 | unresolved_zero_included | -0.009999999999999976 | 0.0 | -0.007500000000000007 |
| 13 | schedule | 6 | neutral_periodic | neutral_no_sleep | H4 | 26 | unresolved_zero_included | 27 | unresolved_zero_included | 0.009999999999999976 | 0.0 | 0.007500000000000007 |
| 14 | schedule | 7 | neutral_adaptive | neutral_no_sleep | H4 | 28 | interval_ineligible | 29 | interval_ineligible | 0.0 | 0.0 | 0.0 |
| 15 | schedule | 8 | neutral_adaptive | neutral_periodic | H4 | 30 | unresolved_zero_included | 31 | unresolved_zero_included | -0.009999999999999976 | 0.0 | -0.007500000000000007 |
| 16 | combined | 0 | full | minus_replay | H1, H2, H3, H4 | 32 | unresolved_zero_included | 33 | unresolved_zero_included | 0.0375 | -0.002499999999999991 | 0.012500000000000011 |
| 17 | combined | 1 | full | minus_gating | H1, H2, H3, H4 | 34 | unresolved_zero_included | 35 | unresolved_zero_included | -0.009999999999999986 | -0.004999999999999993 | -0.014999999999999996 |
| 18 | combined | 2 | full | minus_structure | H1, H2, H3, H4 | 36 | unresolved_zero_included | 37 | unresolved_zero_included | 0.01000000000000002 | 0.0050000000000000044 | 0.0050000000000000044 |
| 19 | combined | 3 | full | minus_schedule | H1, H2, H3, H4 | 38 | unresolved_zero_included | 39 | unresolved_zero_included | 0.0625 | 0.027500000000000014 | 0.030000000000000006 |
| 20 | combined | 4 | full | minus_difficulty | H1, H2, H3, H4 | 40 | unresolved_zero_included | 41 | unresolved_zero_included | -0.01499999999999998 | -0.017499999999999995 | -0.01749999999999998 |
| 21 | combined | 5 | full | minus_homeostasis | H1, H2, H3, H4 | 42 | unresolved_zero_included | 43 | unresolved_zero_included | 0.007500000000000007 | -0.01499999999999999 | -0.010000000000000009 |
| 22 | combined | 6 | full | minus_reset | H1, H2, H3, H4 | 44 | unresolved_zero_included | 45 | unresolved_zero_included | 0.019999999999999997 | 0.012500000000000011 | 0.009999999999999998 |
| 23 | combined | 7 | full | backprop_off | H1, H2, H3, H4 | 46 | unresolved_zero_included | 47 | unresolved_zero_included | -0.09999999999999999 | -0.03749999999999998 | -0.075 |
| 24 | combined | 8 | full | pc_off | H1, H2, H3, H4 | 48 | unresolved_zero_included | 49 | unresolved_zero_included | 0.0025000000000000243 | -0.004999999999999993 | 0.0050000000000000044 |
| 25 | combined | 9 | full | neutral_off | H1, H2, H3, H4 | 50 | unresolved_zero_included | 51 | unresolved_zero_included | 0.0025000000000000243 | -0.004999999999999993 | 0.0050000000000000044 |
| 26 | combined | 10 | full | backprop_full_replay | H1, H2, H3, H4 | 52 | unresolved_zero_included | 53 | unresolved_zero_included | -0.1025 | -0.03749999999999998 | -0.0725 |
| 27 | combined | 11 | full | pc_full_replay | H1, H2, H3, H4 | 54 | unresolved_zero_included | 55 | unresolved_zero_included | -0.004999999999999982 | -0.007499999999999984 | -0.007499999999999995 |
| 28 | combined | 12 | full | neutral_full_replay | H1, H2, H3, H4 | 56 | unresolved_zero_included | 57 | unresolved_zero_included | -0.004999999999999982 | -0.007499999999999984 | -0.007499999999999995 |
| 29 | combined | 13 | full | periodic_structure_only | H1, H2, H3, H4 | 58 | unresolved_zero_included | 59 | unresolved_zero_included | -0.02749999999999999 | -0.03749999999999999 | -0.059999999999999984 |
| 30 | combined | 14 | full | backprop_14_off | H1, H2, H3, H4 | 60 | unresolved_zero_included | 61 | unresolved_zero_included | -0.09249999999999999 | -0.03249999999999999 | -0.06999999999999999 |
| 31 | combined | 15 | full | pc_14_off | H1, H2, H3, H4 | 62 | unresolved_zero_included | 63 | unresolved_zero_included | 0.06500000000000002 | 0.0825 | 0.03250000000000001 |
| 32 | combined | 16 | backprop_full_replay | backprop_off | H1, H2, H3, H4 | 64 | unresolved_zero_included | 65 | unresolved_zero_included | 0.002499999999999991 | 0.0 | -0.0025000000000000022 |
| 33 | combined | 17 | pc_full_replay | pc_off | H1, H2, H3, H4 | 66 | unresolved_zero_included | 67 | unresolved_zero_included | 0.007500000000000007 | 0.002499999999999991 | 0.0125 |
| 34 | combined | 18 | neutral_full_replay | neutral_off | H1, H2, H3, H4 | 68 | unresolved_zero_included | 69 | unresolved_zero_included | 0.007500000000000007 | 0.002499999999999991 | 0.0125 |
| 35 | combined | 19 | backprop_14_off | backprop_off | H1, H2, H3, H4 | 70 | unresolved_zero_included | 71 | unresolved_zero_included | -0.007500000000000007 | -0.004999999999999993 | -0.0050000000000000044 |
| 36 | combined | 20 | pc_14_off | pc_off | H1, H2, H3, H4 | 72 | unresolved_zero_included | 73 | unresolved_zero_included | -0.062499999999999986 | -0.0875 | -0.027500000000000004 |
| 37 | combined | 21 | periodic_structure_only | neutral_off | H1, H2, H3, H4 | 74 | unresolved_zero_included | 75 | unresolved_zero_included | 0.030000000000000016 | 0.032499999999999994 | 0.06499999999999999 |
| 38 | parent | 0 | usage_growth | scheduled_growth | H2 | 76 | unresolved_zero_included | 77 | unresolved_zero_included | 0.02749999999999999 | 0.009999999999999998 | 0.034999999999999996 |
| 39 | parent | 1 | usage_growth | random_growth | H2 | 78 | unresolved_zero_included | 79 | unresolved_zero_included | 0.037499999999999985 | 0.007499999999999995 | 0.04750000000000002 |
| 40 | parent | 2 | scheduled_growth | random_growth | H2 | 80 | unresolved_zero_included | 81 | unresolved_zero_included | 0.009999999999999993 | -0.0025000000000000022 | 0.012500000000000022 |
| 41 | parent | 3 | usage_growth | backprop_off | H2 | 82 | unresolved_zero_included | 83 | unresolved_zero_included | -0.18 | -0.004999999999999982 | -0.07 |
| 42 | parent | 4 | usage_growth | pc_off | H2 | 84 | unresolved_zero_included | 85 | unresolved_zero_included | 0.02999999999999998 | 0.015000000000000003 | 0.05500000000000001 |
| 43 | parent | 5 | usage_growth | neutral_off | H2 | 86 | unresolved_zero_included | 87 | unresolved_zero_included | 0.02999999999999998 | 0.015000000000000003 | 0.05500000000000001 |
| 44 | parent | 6 | usage_growth | backprop_13_off | H2 | 88 | unresolved_zero_included | 89 | unresolved_zero_included | -0.18250000000000002 | 0.0025000000000000135 | -0.08249999999999999 |
| 45 | parent | 7 | usage_growth | pc_13_off | H2 | 90 | unresolved_zero_included | 91 | unresolved_zero_included | 0.049999999999999975 | 0.095 | -0.009999999999999998 |
| 46 | parent | 8 | scheduled_growth | backprop_off | H2 | 92 | unresolved_zero_included | 93 | unresolved_zero_included | -0.20749999999999996 | -0.01499999999999998 | -0.10500000000000001 |
| 47 | parent | 9 | scheduled_growth | pc_off | H2 | 94 | unresolved_zero_included | 95 | unresolved_zero_included | 0.0024999999999999927 | 0.0050000000000000044 | 0.020000000000000007 |
| 48 | parent | 10 | scheduled_growth | neutral_off | H2 | 96 | unresolved_zero_included | 97 | unresolved_zero_included | 0.0024999999999999927 | 0.0050000000000000044 | 0.020000000000000007 |
| 49 | parent | 11 | scheduled_growth | backprop_13_off | H2 | 98 | unresolved_zero_included | 99 | unresolved_zero_included | -0.21000000000000002 | -0.007499999999999984 | -0.11749999999999998 |
| 50 | parent | 12 | scheduled_growth | pc_13_off | H2 | 100 | unresolved_zero_included | 101 | unresolved_zero_included | 0.022499999999999985 | 0.08499999999999999 | -0.045 |
| 51 | parent | 13 | random_growth | backprop_off | H2 | 102 | unresolved_zero_included | 103 | unresolved_zero_included | -0.21749999999999997 | -0.012499999999999978 | -0.11750000000000002 |
| 52 | parent | 14 | random_growth | pc_off | H2 | 104 | unresolved_zero_included | 105 | unresolved_zero_included | -0.0075000000000000015 | 0.007500000000000007 | 0.007499999999999984 |
| 53 | parent | 15 | random_growth | neutral_off | H2 | 106 | unresolved_zero_included | 107 | unresolved_zero_included | -0.0075000000000000015 | 0.007500000000000007 | 0.007499999999999984 |
| 54 | parent | 16 | random_growth | backprop_13_off | H2 | 108 | unresolved_zero_included | 109 | unresolved_zero_included | -0.21999999999999997 | -0.004999999999999982 | -0.13000000000000003 |
| 55 | parent | 17 | random_growth | pc_13_off | H2 | 110 | unresolved_zero_included | 111 | unresolved_zero_included | 0.0125 | 0.0875 | -0.057500000000000016 |
| 56 | parent | 18 | backprop_13_off | backprop_off | H2 | 112 | unresolved_zero_included | 113 | unresolved_zero_included | 0.0025000000000000135 | -0.007499999999999995 | 0.012499999999999989 |
| 57 | parent | 19 | pc_13_off | pc_off | H2 | 114 | unresolved_zero_included | 115 | unresolved_zero_included | -0.019999999999999997 | -0.07999999999999999 | 0.065 |
