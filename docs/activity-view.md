# Who made each confirmation decision?

In the schedule family, one neutral controller decides for three matched
arms. Count the decision once, under the controller. The followers can
report sleep attempts while their individual commit status stays unknown.

## Export the saved activity

From the checkout, use an approved, isolated copy of the two
[P6.12b2a results](p612-confirmation-activity.md). Place
`p612-confirmation-activity.result.json` and
`p612-confirmation-activity-repeat.result.json` directly under the runs root.
Each must match the published 36,742,525 bytes and SHA-256. The repeat
checks reproducibility of the stored projection and adds no seeds.

```powershell
python -B -m scripts.confirmation_activity_view --runs-dir ABS_RUNS --output-dir ABS_FRESH
```

Replace both placeholders with absolute local physical paths on disjoint,
quiescent trees (D: on Windows). Use an existing parent and a new output
directory name. Avoid links, junctions and `..` components. The exporter
checks both whole files before decoding and again after writing
`activity.json` (at most 4 MiB) and `activity.md` (at most 32,768 bytes).
Use only a successful export with a complete `manifest.json` written last.
Check its `p612-confirmation-activity-export-v1` schema, `python` version
and each named input and output against `bytes` and `sha256`. Ordinary
refusals exit 2. Preserve partial attempts and use a fresh destination.

## Trace a row

1. Find a family and arm in `activity.md`. Each row spans ten seeds.
   **Recorded** and **Absent** count seed cells with and without their own
   transaction ledger. Read **Sleep attempts** as the original counter.
   In a recorded cell, accepted plus rolled back equals attempts. A skip
   records a decision without a guard attempt. A zero means the ledger
   recorded no outcomes of that kind. `unmeasured` preserves missing counts even
   when the attempt counter reads zero.
2. Filter `activity.json` → `cells` by `family`, `arm` and `seed`. Check
   `transaction_scope` and `recorded_transaction_outcomes`. Sleep, combined
   and parent arms own records, as do schedule `neutral_*` controllers.
   Match a controller to the policy name after removing `neutral_`.
   Schedule followers and wide controls, gating and replay have null
   outcome counts. An empty `decision_indices` alone cannot distinguish a
   recorded inactive arm from a missing ledger.
3. Follow each zero-based index into `decisions` in stored order. Read
   `owner`, `owner_scope`, `phase`, `epoch`, `reason` and `trigger_reason`
   alongside `outcome`. A skipped decision has a null `guard`. Guarded
   sleep and schedule decisions show pre and post accuracy. Combined and
   parent also carry tolerance, examples scored and the saved `delta`.
   Its sign is **pre minus post**, so an improvement can be negative.
   Leave absent fields absent.
4. Read `replay_offers` separately. Each replay seed has ordinals 0–5,
   phases a then b at epochs 4, 8 and 12. The 60 offers describe opportunities.
   Individual replay commits remain unmeasured. The public view omits
   sample identifiers, proposals, raw events and private source paths.

## Check the units

Compare `coverage` with the original 560 cells in 60 family/seed contexts.
Of 3,650 decisions, 735 were accepted, 35 rolled back and 2,880 skipped.
The 770 guarded attempts include the rollbacks. A transaction can cover
multiple updates. The [cost report](p610-outcome-cost-presentation.md)
counts 46 rejected replay updates within 15,210 executed optimizer updates.
Work still costs resources when the guard reverses it. Process timings and
RSS cannot be allocated to individual arms from these counts.

The two original source preflights failed before derivation. The subsequent
activity audit covered stored records. The [later publication
audit](p612-current-findings-publication.md) closed P6.12 within its original
scope. H1–H4 remain [unresolved](p612-complete-findings.md). Acceptance,
inactivity and shared controller decisions alone establish no causal benefit.

## Decision ownership by family and arm
