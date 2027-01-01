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

## Saved decisions and paired statements

