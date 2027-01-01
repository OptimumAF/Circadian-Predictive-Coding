# Read the six fixed development pilots

Start with one family, one seed and two arms. Find both rows on the first
page for that family, then read their ordered difference on the next page.
The [development ledger](p612-development-findings.md) keeps every setting,
including ties and losses. These are outer-selection scores. The word
`final` in `final_mean_task_accuracy` refers to when the pilot measured the
two tasks. Confirmation and final-test roles are separate.

## Follow a difference back to the cells

Read the three accuracies as fractions. **A after A** measures task A at
the first boundary, including any boundary sleep. **A after B** and **B
after B** measure both tasks after training on B. The final mean weights
those last two accuracies equally. Each pair subtracts the right arm from
the left within the same seed. Both pages and
`ledger.json` preserve source precision. Use the printed values beside the
markers for small differences.

Signed forgetting subtracts A after B from A after A. Positive means A
declined and negative means A improved. In a pair, a lower forgetting
value can come from a weaker starting point. Check both A scores before
attributing a difference to retention.

Where reported, retention divides A after B by A after A. Values above one
mean A improved. Sleep seed 67's `pc_12` started at zero, so its ratio is
`null`. Gating omits the ratio, shown as `absent`. The five differences
cover the three accuracies, the final mean and signed forgetting.

## What to look for in each family

PC means predictive coding. The examples use the original reports' rounded
accuracy fractions.

| Pages | Family | Within-seed reading |
| --- | --- | --- |
| 01–02 | [Gating](p63-gating-pilot-results.md) | On seed 41 gating started A at .750000 versus .833333 for neutral. Both ended A at .916667. The lower forgetting value came entirely from the start. |
| 03–04 | [Replay](p63-replay-factor-pilot-results.md) | PC replay raised final mean by .020833 on seeds 41 and 43 and tied on 59. Neutral circadian matched PC. Backprop replay lost .041667 on 59. Replay added updates. |
| 05–06 | [Sleep](p63-sleep-factor-development-results.md) | Structure gained .083333 on A at the boundary on seed 67 and tied neutral on both endpoints. On 71 it scored .083333 lower on B. Homeostasis and gated reset tied their own controls throughout. |
| 07–08 | [Schedule](p63-schedule-factor-development-results.md) | Adaptive never triggered and matched no sleep. Periodic replay improved PC and neutral final mean by .312500 on seed 79. Backprop tied across schedules. |
| 09–10 | [Combined](p63-combined-factor-development-results.md) | On 263 the full model retained more A than replay-matched PC but lost enough B to lower final mean by .0625. The same comparison gained .020833 on 269 and tied on 271. |
| 11–12 | [Parent selection](p63-parent-factor-development-results.md) | Usage and random growth tied on final mean across all three seeds. On 353 usage began A higher and ended A equal to random. Scheduled growth gained .020833 over random on that seed alone. |

## Trace provenance and costs

For gating and replay, the ledger projected 12 declared differences from
the original cells. Follow both arms' `result_pointer` values into that
family's development result. A null pair pointer here marks the projection.
The other 162 pairs point directly to stored contrasts. Both kinds reuse
the same scored cells.

The 20 audits cover original and repeat development workers for all six
families plus paired training preflights for sleep, schedule, combined and
parent. Match family, stage and attempt before comparing elapsed time and
peak memory. Missing RSS means unmeasured. Worker timing includes different
overheads by pilot. Update counts, buffer bytes and worker totals cannot
supply per-arm elapsed time.

Each family has three seeds. Gating and replay share seeds 41, 43 and 59.
The ledger covers **18 family/seed instances and 15 distinct sources**.
Repeats reuse inputs. Replay had an early score preview before the source
freeze. Earlier unsuccessful campaigns remain outside these six pilots.
Three seeds per family leave substantial uncertainty. The fixed pilots
selected no candidate by score and supply no pooled ranking, new interval
or release authority.
