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

## Verified proposal index
