# How to read the historical paired intervals

**All 105 available simultaneous primary intervals include zero.** Eleven
other statements have no eligible interval. The [published findings](p612-complete-findings.md)
leave H1–H4 unresolved in the measured settings. Neither a winner nor
equivalence follows.

## Follow one row

Find the family, then read the arms in their printed order. The
[paired analysis](p611-confirmation-analysis.md) takes **left minus right**
within each source seed before summarizing differences. Both arms used the
same independent confirmation final examples. Values are accuracy fractions.

- **Final mean accuracy** weights A and B equally after B. A positive
  difference favors the left arm on this endpoint.
- **Signed forgetting** subtracts A after B from A after A. A negative
  difference means the left arm lost less, or gained more. A weaker starting
  point can also reduce the measured drop. Check
  [both A endpoints](matrix-reading.md) before attributing a retention benefit.

Each family uses its ten planned seeds. Gating and replay share ten source
IDs. The [scored protocol](p67-confirmation-scored-results.md) records 60
family/seed groups and 50 distinct source seeds. Keep families separate.
Each task's 40 examples contribute to its accuracy. The seed is the unit of
replication. Repeating the same computation adds no independent observations.

## Why the two 95% intervals differ

The marginal interval describes one comparison. The simultaneous interval
addresses **58 ordered pairs on two primary metrics** across all six families.
Both use the same paired mean and standard error. The sample SD describes
variation in the ten differences. The standard error describes uncertainty
in their mean. The frozen two-sided
Student t rule uses nine degrees of freedom. The marginal critical value is
`2.2621571627982053`. The Bonferroni critical value is `5.403490569214909`,
with 0.05/232 in each tail. All 116 statements count, including inactive arms
and ties. Use the simultaneous limits for the planned primary claims. Keep
the original endpoints even when they extend beyond a metric's range.

Bonferroni permits dependent contrasts. The underlying intervals still
assume independent source seeds and approximately normal paired differences.
Small, discrete samples can give poor coverage. The
[three-seed development forecasts](precision-reading.md) address a separate
planning question. They cannot supply missing prelaunch count justification.

## Why a bound or a ratio can be missing

Across all 626 vectors, 535 have intervals, 35 show zero observed variance,
54 are descriptive only and two are incomplete. **Eleven of the 35** belong
to the 116 primary comparisons shown on the family pages.

In the [original report](p611-confirmation-report.md), replay's
`backprop_on` minus `backprop_off` has no final mean accuracy interval.
Sleep's `homeostasis_only` minus `neutral_sham` lacks both primary intervals.
All eleven such statements have ten observations and zero reported mean and
sample SD. The `zero_observed_variance` rule suppresses both interval types
when the SD is at most `1e-12`. Keep the original observations and standard
error, including roundoff. Missing bounds leave uncertainty open.

Two arm-level A retention ratios have a different problem. Schedule seed
233, `pc_12_no_sleep`, and parent seed 373, `pc_13_off`, each started A
at zero. Division is undefined (`zero_a_after_a`). Their other scores remain
available. Keep both nulls in seed order. Their vectors retain observed-only
summaries and omit the planned mean, standard error and intervals. Retention
remains descriptive even when complete.

Read any directional difference alongside [recorded costs](p610-outcome-cost-presentation.md).
Each scored process executed 15,210 updates, including 46 rejected replay
updates. Guard exposure, applied replay and capacity can differ across arms.
Whole-process timings and sampled memory cannot establish per-arm efficiency.
