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

## Verified export

The January 1, 2027 readback at `4d9e631e` matched every arm's counter
and every group’s attempt total to the [resource inventory](resources-view.md).
All 3,650 decisions, 60 offers and 56 table rows agreed. For example, the
periodic controller recorded 57 acceptances and three rollbacks. Its two
matched followers have no individual decision counts.

- `activity.json` SHA-256 `9813a736277c2ee0ec12e5daa3a7067f82da137f307a5bd76d023a0871290516`
- `manifest.json` SHA-256 `80b913c68aec4cabc02b1bbb240c2776e4a987f7ba6744ab40a1c379b55328f9`

## Decision ownership by family and arm

| Family | Arm | Decision scope | Seeds | Recorded | Absent | Sleep attempts | Accepted | Rolled back | Skipped |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gating | ordinary_pc | counter only | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| gating | neutral_circadian | counter only | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| gating | chemical_gating | counter only | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| replay | backprop_off | counter only | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| replay | backprop_on | counter only | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| replay | pc_off | counter only | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| replay | pc_on | counter only | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| replay | circadian_off | counter only | 10 | 0 | 10 | 60 | unmeasured | unmeasured | unmeasured |
| replay | circadian_on | counter only | 10 | 0 | 10 | 60 | unmeasured | unmeasured | unmeasured |
| replay | backprop_width12_off | counter only | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| replay | pc_width12_off | counter only | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| sleep | backprop_8 | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| sleep | pc_8 | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| sleep | neutral_sham | arm record | 10 | 10 | 0 | 10 | 10 | 0 | 0 |
| sleep | structure_only | arm record | 10 | 10 | 0 | 10 | 10 | 0 | 0 |
| sleep | homeostasis_only | arm record | 10 | 10 | 0 | 10 | 10 | 0 | 0 |
| sleep | gating_sham | arm record | 10 | 10 | 0 | 10 | 10 | 0 | 0 |
| sleep | gating_reset | arm record | 10 | 10 | 0 | 10 | 10 | 0 | 0 |
| sleep | backprop_12 | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| sleep | pc_12 | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| schedule | backprop_periodic | matched follower | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| schedule | pc_periodic | matched follower | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| schedule | neutral_periodic | neutral controller | 10 | 10 | 0 | 60 | 57 | 3 | 180 |
| schedule | backprop_adaptive | matched follower | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| schedule | pc_adaptive | matched follower | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| schedule | neutral_adaptive | neutral controller | 10 | 10 | 0 | 0 | 0 | 0 | 240 |
| schedule | backprop_no_sleep | matched follower | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| schedule | pc_no_sleep | matched follower | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| schedule | neutral_no_sleep | neutral controller | 10 | 10 | 0 | 0 | 0 | 0 | 240 |
| schedule | backprop_12_no_sleep | wide control | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| schedule | pc_12_no_sleep | wide control | 10 | 0 | 10 | 0 | unmeasured | unmeasured | unmeasured |
| combined | backprop_off | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| combined | pc_off | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| combined | neutral_off | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| combined | backprop_full_replay | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| combined | pc_full_replay | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| combined | neutral_full_replay | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| combined | full | arm record | 10 | 10 | 0 | 60 | 57 | 3 | 180 |
| combined | minus_replay | arm record | 10 | 10 | 0 | 60 | 54 | 6 | 180 |
| combined | minus_gating | arm record | 10 | 10 | 0 | 60 | 56 | 4 | 180 |
| combined | minus_structure | arm record | 10 | 10 | 0 | 60 | 60 | 0 | 180 |
| combined | minus_schedule | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 240 |
| combined | minus_difficulty | arm record | 10 | 10 | 0 | 60 | 55 | 5 | 180 |
| combined | minus_homeostasis | arm record | 10 | 10 | 0 | 60 | 55 | 5 | 180 |
| combined | minus_reset | arm record | 10 | 10 | 0 | 60 | 57 | 3 | 180 |
| combined | periodic_structure_only | arm record | 10 | 10 | 0 | 60 | 54 | 6 | 180 |
| combined | backprop_14_off | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| combined | pc_14_off | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| parent | backprop_off | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| parent | pc_off | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| parent | neutral_off | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| parent | usage_growth | arm record | 10 | 10 | 0 | 60 | 60 | 0 | 180 |
| parent | scheduled_growth | arm record | 10 | 10 | 0 | 60 | 60 | 0 | 180 |
| parent | random_growth | arm record | 10 | 10 | 0 | 60 | 60 | 0 | 180 |
| parent | backprop_13_off | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| parent | pc_13_off | arm record | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
