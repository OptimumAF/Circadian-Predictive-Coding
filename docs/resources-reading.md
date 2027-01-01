# Which resource figures belong to an arm?

Use the [historical P6.10a inventory](p610-resource-inventory.md) to ask
how much work an arm executed, what its family shared and what the process
observed. Each question has a different unit of observation.

| Where to look | What the record supports |
| --- | --- |
| One of 560 arm rows | Work counters, replay exposure, parameters and owned arrays where recorded |
| One of 60 family/seed contexts | Shared replay supply, group storage and guard work |
| One of four process segments | Audit and worker elapsed seconds, sampled resident memory and whole-run work |

Read each field's **status, unit, scope and reason** before using its value.
The 12,880 fields include 1,940 measured, 8,960 derived and 1,980 unmeasured.
A measured zero records an observation. A derived zero can follow from a
disabled mechanism. A missing measurement stays unknown.

## Follow work through a rollback

The historical ledger counts 13,440 wake updates, 1,724 applied replay updates
and 46 replay updates that ran before rejection. **All 15,210 consumed work.**
A restored checkpoint can hide those rejected executions. Committed replay
presentations can reuse the same example. Distinct applied IDs count it once
per arm. A shared offer alone says nothing about which arm trained on it.

Latent iterations exclude prediction, guard and selection work. A baseline
with zero latent loops still executed its wake updates.
The guard record separately identifies 770 guarded attempts, 1,540 prediction
calls and 28,320 examples. None of these counters yields FLOPs or duration.

## Separate retained arrays from peak memory

Count a shared first-in, first-out buffer once per family and seed. The
historical total before checkpoint copies includes 7,680 shared bytes and
38,400 model-owned bytes. The 46,080 bytes cover retained labeled arrays.
Exclude temporary copies, object overhead and parameters from that figure.
Never add successive checkpoints together as if they were live at once.

Each arm has three observed capacities, initially and after tasks A and B.
The 25,400 history points also include recorded wake, epoch and transaction
boundaries where available. A split can briefly widen a layer before pruning
or rollback. The peak includes that proposed width. The derived parameter
count uses four times the width plus one for this fixed input and output
shape. The history leaves activity between recorded points unknown.

## Keep the four process records separate

Training and scored execution each have an original and a repeat. For example,
the original training audit recorded 44.2459790 seconds overall and
32.5046013 seconds in its worker. The worker interval sits inside the audit
interval. Keep the two values separate. The scored process includes training
and validation as well as final evaluation.
Subtracting training time from scored time cannot isolate scoring. Repetition
checks reproducibility and adds no independent seeds or arm work to the ledger.
Peak resident set size (RSS) covers the sampled process and can miss a spike.
Per-arm wall time, peak RSS and isolated sleep or guard duration remain
unmeasured. Dividing process observations among arms would invent values.

## What later reporting resolved

Of the original gaps, 1,680 concern those isolated costs. Another 300 concern
owned replay bytes absent from the method rows. The [checkpoint review](p610-retention-costs.md)
later resolved ownership separately for all 1,680 checkpoints. The historical
inventory keeps its original nulls and pending flags.

The [acceptance audit](p610-original-acceptance-audit.md) preserves the first
240-second reporting timeout. Its outstanding claim invalidated the apparent
completion. Later complete operations passed under that same limit. The
[outcome and cost tables](p610-outcome-cost-presentation.md) then supported
the original P6.10 criteria within the recorded scopes.
This historical display adds no observations, attribution or model ranking.
