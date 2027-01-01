# Did the planning checks certify a five-point margin at ten seeds?

**Neither recorded check certified that precision.** Ten seeds per family
fit the update ceiling. The original plan reserved them in advance, but
the record lacks a variability-based count decision before release.
The historical confirmation retains its original scope.

## Start with the paired observations

The [retrospective pilot report](p67-pilot-variability.md) covers 168
development cells in six families. Match the two arms on the same seed and
subtract right from left. Positive mean accuracy differences favor the left
arm. Signed forgetting subtracts A accuracy after B from A accuracy after A.
A smaller drop can reflect a lower starting score. Check
[both A endpoints](development-ledger-reading.md) first.

All 58 named pairs contribute both metrics. The 116 vectors contain 348
differences in their original three-seed order. Gating and replay share
sources. Repeats check byte agreement and add no independent seeds.
Keep matched controls, planned wider references, inactive arms, ties and
losses. Replay work, guard calls and capacity differ across arms.

## Read three distinct quantities

1. **Retrospective forecast.** The pilot report carries each observed sample
   standard deviation forward to ten, assuming unchanged dispersion. The
   marginal and Bonferroni simultaneous half-width forecasts use the original
   critical values with nine degrees of freedom. Three outer-selection seeds
   give weak evidence about spread on independent final roles.
2. **Normal sensitivity.** The [feasibility report](p67-precision-feasibility.md)
   froze a 0.05 simultaneous mean half-width across all 116 statements before
   calculating feasibility, independently of earlier confirmation outcomes.
   Five percentage points correspond to two decisions on a 40-example task.
   The calculation assumes independent normal differences and bounds the
   standard deviation with two degrees of freedom. Its count sensitivity
   holds the original multiplier fixed across counts.
   The outcomes are discrete. The separate variance and mean error budgets
   give no joint 95% guarantee. **None of 90 forecasts met the target at ten.**
   The other 26 retain null forecasts for constant or roundoff-scale variation.
   Raw values and spread remain visible down to the `1e-12` tolerance and
   below. A null leaves precision unresolved.
3. **Bounded check.** This separate calculation assumes independent source
   replications within each vector and uses the full possible range, even
   for a constant pilot. It certified none at ten. The reported sufficient
   counts of 6,754 for mean accuracy and 27,016 for signed forgetting are
   conservative. Smaller counts might suffice. Neither figure authorizes a run.

## Keep the complete budget

The [fixed scope](p67-confirmation-scope.md) covers 56 arms per replication.
Its maximum optimizer updates include rejected replay.

| Gating | Replay | Sleep | Schedule | Combined | Parent | All six |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 72 | 228 | 216 | 338 | 516 | 192 | 1,562 |

Ten complete replications allow at most 15,620 updates under the 16,000 cap.
Eleven exceed it. The original plan also allowed up to 920 guard calls. The
600-second wall and 512 MiB worker RSS limits remain prospective. Sampling
every 5 ms can miss peaks. Future fit costs are unknown.

The pilot first failed a fixture and a type check on duplicate module names.
A wrong gate path then stopped the first audit before helper import. Its
worker time and terminal guard counts remain unknown. Feasibility first
failed lint on an unused import. The corrected saved-report checks retained
those failures and the shared 180-second local limits. The complete ledger
reader kept its own 120-second limit. The pilot audit attempts together took
70.0921196 seconds. The feasibility audit parent recorded 69.2071151 seconds.
These times cover saved-report work only.

## Decision boundary

Any future ten-seed plan stays exploratory. The
[prospective contract](p67-prospective-confirmation-contract.md) requires
an audit of prior use and fresh ordered independent sources, seeds and final
roles. Freeze controls, count, metrics, contrasts, stopping and caps before
release. Preserve prior failures and spent limits.

Under [#30](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/30), runtime checks
j3 and j3a remain open. The j3b correction preserved 58 unchanged files
against 59 required. Prior time and byte failures stand. The j6b2 gate
reopened. The owner deferred j6c and the
[execution guard](p67-runtime-execution-guard.md). P6.7d3 still requires
separate authorization after complete isolation and reproducibility checks,
followed by all predeclared work, repeats and independent readbacks.
This display makes no count decision or winner selection.
