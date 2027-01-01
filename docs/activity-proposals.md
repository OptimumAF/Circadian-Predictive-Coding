# Which proposed changes survived the guard?

Pick a **family, owner and outcome** below. Filter `proposals.csv` and
keep `index` when sorting. It gives the zero-based position in the
[activity view](activity-view.md) under
`decisions`. In the original CSV the physical line is `index + 2`.

Match seed, phase, epoch and outcome before reading the counts. The
activity view adds `reason`, `trigger_reason` and `guard`. Keep phase
`a` and `b` separate because both count epochs from 1 to 12. A skipped row
has no guard. Sleep records only the fixed A boundary at epoch 12.

## Read the counts side by side

Compare `proposed_*` before the guard with `applied_*` after the verdict.
`rolled_back` preserves the proposal and clears the applied count.
`accepted` may still show zero changes. `skipped` records an idle opportunity.
Keep `0` distinct from the literal `null` in the CSV and `unknown` in the
table. Sum recorded fields only.

| Column suffix | Unit | What to count |
| --- | --- | --- |
| `splits` | Parent and child pair | One pair per split |
| `prunes` | Unit removed | Physical removals, including older pending prunes finalized here |
| `replay` | Update | Saved replay steps under the decision owner |

The [prune record](../src/core/sleep_telemetry.py) separates scheduled
candidates from units removed. Marking alone leaves the width intact.

- **Sleep** records split and removal lists. It records applied replay as
  zero but leaves proposed replay unknown.
- **Schedule** records replay work. Its split and prune columns remain
  unknown. Join policy `periodic` to controller `neutral_periodic`. The
  three matched methods have the same ordered replay record. Count it
  once. The controller's verdict covers one transaction.
- **Combined and parent** report the event's split pairs, removals and
  replay counts. On a skipped event the recorded work fields are zero.
  In the activity view the signed guard delta is pre minus post. A gain
  can give a negative value. Read the saved `delta` against `tolerance`.
  Guarded sleep and schedule show both accuracies separately.

## Trace a parent selector across tasks

Filter `parent` by seed and owner. Keep rows in index order.
`selector_calls_before`, `selector_calls_proposed` and `selector_calls_after`
are cumulative snapshots. Start at zero. Each `before` carries the previous
`after` across epochs and phases. Other families have three nulls. Never sum
snapshots.

The [fixed plan](../src/app/continual_parent_factor_manifest.py) schedules
one addition at global epochs 4, 8, 12, 16 and 20. B epoch 4 is global epoch
16. A growth proposal advances `proposed` by one call. Acceptance retains
that count. A rollback restores `before`. Skips leave the count
unchanged. B epoch 12 is global epoch 24. Its guard can run without another
addition. All three counts then agree.

## Reconcile four different totals

The [saved scope](../src/app/historical_activity.py) covers 560 cells in
60 family/seed groups. Gating and replay have no individual decision ledger.

| Family | How to reconcile the saved order | Decisions |
| --- | --- | ---: |
| Sleep | Five boundary transactions on each of ten seeds | 50 |
| Schedule | Three controllers × 24 epochs × ten seeds | 720 |
| Combined | Nine arms × 24 epochs × ten seeds | 2,160 |
| Parent | Three growth arms × 24 epochs × ten seeds | 720 |

1. **3,650 decisions** include 2,880 skips. Both `adaptive` and `no_sleep`
   skipped all 240 schedule opportunities apiece.
2. **770 attempts** consist of 735 acceptances and 35 rollbacks. Periodic
   schedule had 57 acceptances and three rollbacks. At two updates per attempt
   the controller proposed 120 and retained 114. Leave follower verdicts null.
3. **60 replay offers** remain in the activity view under `replay_offers`.
   Their boundaries occur at epochs 4, 8 and 12 in each phase. They give
   no individual commit status.
4. **46 rejected replay updates** still cost work. The
   [training totals](p67-confirmation-training-results.md) charge six to
   schedule and forty to combined within 15,210 executed updates. Schedule's
   114 retained controller updates account for 342 matched arm updates.
   Use the
   [cost report](p610-outcome-cost-presentation.md) for process costs.
   [Update counts](resources-reading.md) cannot price individual arms.

## Export the public counts

Use the two private [accepted results](p612-confirmation-activity.md)
directly under `$runs`. Each must have **36,742,525 bytes** and SHA-256
`8b57d61b8728a1b83f046abddd3f9a4be4e994b600744e7f82fdde43f239a24c`.

- `p612-confirmation-activity.result.json`
- `p612-confirmation-activity-repeat.result.json`

Set `$new` to a fresh directory under an existing parent outside the runs tree.
Use absolute physical paths on D: on Windows. Keep both trees stable and
disjoint. Avoid links, junctions and `..`. For an approved export under
project resource controls use the physical checkout root.

```powershell
python -B -m scripts.export_activity_proposals --runs-dir "$runs" --output-dir "$new"
```

Check both whole files before decoding and again after both UTF-8 LF
outputs close. Allow at most 1 MiB for `proposals.csv`, 32 KiB for `index.md`
and 16 KiB for `manifest.json` written last. Require exit zero. Check schema
`p612-activity-proposals-v1`, the Python version and both `inputs` and
`outputs` by leaf name, `bytes` and `sha256`. Retain partial files and errors.
An ordinary refusal exits 2. Each attempt needs a fresh destination.

Both original source preflights failed before fixtures or derivation.
The saved-input audit and [later publication](p612-current-findings-publication.md)
kept separate scopes. A repeat adds no seeds. H1–H4 remain
[unresolved](p612-complete-findings.md). A count cannot establish causation.
Keep private IDs, random state and role records out of public exports.

## Verified export

The January 1, 2027 readback at `bb5efc13` matched every field in 3,650
decision rows and all 40 group totals. Three schedule rollbacks accounted
for six rejected replay updates. Another 32 combined rollbacks accounted
for 40. Together they reconcile the [46 rejected updates](resources-view.md)
in the original cost report. The combined rollbacks also reversed three
proposed splits and 27 proposed removals. The schedule record lacks those
structural counts.

Across the 30 parent arm and seed histories, the last retained call counts
sum to 150. This uses just the last snapshot of each history. The separate
60 replay offers supply no individual commit decisions.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `proposals.csv` | 259,349 | `32c17b8a7cf3c16b61c492440ac2490c089305a30f04643a5330f21e046960cf` |
| `index.md` | 4,190 | `c9b2cddfef042fc24bf709954b41695e6952752a12c365b666d71e518d373f63` |
| `manifest.json` | 572 | `a5e400755fd3c35487a8dbe95269b6bd76031cc532560a6446367b39b28bbacf` |

## Verified proposal index

### Proposed and applied work

Filter `proposals.csv` by family, owner and outcome. The zero-based
index follows saved decision order. In sleep, combined and parent,
each arm owns its decision. Three matched methods share a schedule
controller's decision. Count its replay updates once.

Splits count split pairs. Prunes count removed units in the proposed
or applied change. Pending candidates stay outside those counts.
Replay counts optimizer updates. Rolled-back replay updates still cost
work. Skips bypass the guard. An accepted decision can add zero units.

The CSV uses `null` for missing counts, shown here as `unknown`.
Sleep lacks proposed replay counts. Schedule lacks structural counts.
The 60 offers in the replay family give context only. Individual
commits stay unmeasured. A recorded zero remains zero.

Compare the three parent selector snapshots in one row. A rollback
restores the earlier call count. Adding snapshots across decisions
would count prior calls repeatedly. Other families lack this counter.

| Family | Owner | Outcome | Decisions | Proposed splits | Applied splits | Proposed prunes | Applied prunes | Proposed replay | Applied replay |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sleep | neutral_sham | accepted | 10 | 0 | 0 | 0 | 0 | unknown | 0 |
| sleep | structure_only | accepted | 10 | 10 | 10 | 10 | 10 | unknown | 0 |
| sleep | homeostasis_only | accepted | 10 | 0 | 0 | 0 | 0 | unknown | 0 |
| sleep | gating_sham | accepted | 10 | 0 | 0 | 0 | 0 | unknown | 0 |
| sleep | gating_reset | accepted | 10 | 0 | 0 | 0 | 0 | unknown | 0 |
| schedule | periodic | skipped | 180 | unknown | unknown | unknown | unknown | 0 | 0 |
| schedule | adaptive | skipped | 240 | unknown | unknown | unknown | unknown | 0 | 0 |
| schedule | no_sleep | skipped | 240 | unknown | unknown | unknown | unknown | 0 | 0 |
| schedule | periodic | rolled_back | 3 | unknown | unknown | unknown | unknown | 6 | 0 |
| schedule | periodic | accepted | 57 | unknown | unknown | unknown | unknown | 114 | 114 |
| combined | full | skipped | 180 | 0 | 0 | 0 | 0 | 0 | 0 |
| combined | minus_replay | skipped | 180 | 0 | 0 | 0 | 0 | 0 | 0 |
| combined | minus_gating | skipped | 180 | 0 | 0 | 0 | 0 | 0 | 0 |
| combined | minus_structure | skipped | 180 | 0 | 0 | 0 | 0 | 0 | 0 |
| combined | minus_schedule | skipped | 240 | 0 | 0 | 0 | 0 | 0 | 0 |
| combined | minus_difficulty | skipped | 180 | 0 | 0 | 0 | 0 | 0 | 0 |
| combined | minus_homeostasis | skipped | 180 | 0 | 0 | 0 | 0 | 0 | 0 |
| combined | minus_reset | skipped | 180 | 0 | 0 | 0 | 0 | 0 | 0 |
| combined | periodic_structure_only | skipped | 180 | 0 | 0 | 0 | 0 | 0 | 0 |
| combined | full | accepted | 57 | 0 | 0 | 25 | 25 | 114 | 114 |
| combined | minus_replay | accepted | 54 | 0 | 0 | 31 | 31 | 0 | 0 |
| combined | minus_gating | accepted | 56 | 0 | 0 | 25 | 25 | 112 | 112 |
| combined | minus_structure | accepted | 60 | 0 | 0 | 0 | 0 | 120 | 120 |
| combined | minus_difficulty | accepted | 55 | 0 | 0 | 22 | 22 | 110 | 110 |
| combined | minus_homeostasis | accepted | 55 | 0 | 0 | 23 | 23 | 110 | 110 |
| combined | minus_reset | accepted | 57 | 0 | 0 | 8 | 8 | 114 | 114 |
| combined | periodic_structure_only | accepted | 54 | 27 | 27 | 34 | 34 | 0 | 0 |
| combined | full | rolled_back | 3 | 0 | 0 | 3 | 0 | 6 | 0 |
| combined | minus_replay | rolled_back | 6 | 0 | 0 | 6 | 0 | 0 | 0 |
| combined | minus_gating | rolled_back | 4 | 0 | 0 | 3 | 0 | 8 | 0 |
| combined | minus_difficulty | rolled_back | 5 | 0 | 0 | 5 | 0 | 10 | 0 |
| combined | minus_homeostasis | rolled_back | 5 | 0 | 0 | 4 | 0 | 10 | 0 |
| combined | periodic_structure_only | rolled_back | 6 | 3 | 0 | 6 | 0 | 0 | 0 |
| combined | minus_reset | rolled_back | 3 | 0 | 0 | 0 | 0 | 6 | 0 |
| parent | usage_growth | skipped | 180 | 0 | 0 | 0 | 0 | 0 | 0 |
| parent | scheduled_growth | skipped | 180 | 0 | 0 | 0 | 0 | 0 | 0 |
| parent | random_growth | skipped | 180 | 0 | 0 | 0 | 0 | 0 | 0 |
| parent | usage_growth | accepted | 60 | 50 | 50 | 0 | 0 | 0 | 0 |
| parent | scheduled_growth | accepted | 60 | 50 | 50 | 0 | 0 | 0 | 0 |
| parent | random_growth | accepted | 60 | 50 | 50 | 0 | 0 | 0 | 0 |
