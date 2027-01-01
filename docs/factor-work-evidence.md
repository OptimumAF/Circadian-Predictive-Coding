# What happened at the P6.3 sleep boundaries?

These historical train-only reports cover **108 cells**. A cell is one arm
on one development seed. Each family used three seeds and each cell received
24 wake updates. The repeat checked identical result bytes on those same
seeds. Count each cell once and keep both process costs.

At each opportunity, ask which policy triggered, what work ran and what the
guard kept. The guard compares current-task inner accuracy before and after
the proposal and rolls back a drop. An accepted event can leave width intact.

## Why did adaptive replay stay at zero?

In the [schedule report](p63-schedule-factor-preflight-results.md), 11 arms
per seed gave 33 cells. The 216 policy decisions cover three policies at
24 opportunities per seed. The adaptive rule had 15 eligible epochs per
seed. Some passed the plateau check, but none reached the fixed chemical
variance threshold of 0.02. The adaptive arm never attempted sleep.

All 18 periodic attempts passed. The neutral controller supplied the same two
rows to backprop and ordinary predictive coding after each acceptance. Those
consumers had no separate guard. The family recorded 792 wake updates
across all 33 cells and 108 applied replay updates across the periodic trio.
The forced adaptive and rejection tests exercised paths absent from these runs.

## Why count replay after a rollback?

The [combined report](p63-combined-factor-preflight-results.md) covers
51 cells. At 72 shared opportunities, nine controllers recorded 648 decisions.
Eight used periodic guards. The schedule removal never attempted sleep.
Only the full controller supplied accepted replay to the three matched
references. For example, the neutral consumer on seed 263 recorded five
commits and ten replay updates with zero guard attempts of its own.

Of 144 guarded attempts, 126 committed and 18 rolled back during task B.
Restoring the prior state left the execution cost intact. The published
1,530 updates include 1,224 wake, 280 applied replay and 26 rejected replay
updates. Some rejected proposals ran no replay. The full model and its
removal arms proposed no splits. The separate structure-only arm used
different thresholds and bounds. On seed 269 it reached width nine while
proposing a split, then ended at eight. Peak width includes temporary growth.

## Why are there more accepted sleeps than splits?

The [parent report](p63-parent-factor-preflight-results.md) covers 24 cells.
Usage-ranked, cyclic and random selection made 216 decisions across 72
opportunities. Of these, 162 were outside the schedule. All 54 guarded
events committed. The first five events per growth cell added one unit
each, for 45 splits. The last nine events advanced the clock with a zero
add budget at epoch 24. The selectors chose different parents and followed
the same width path from 8 through 11 to 13. Wider controls started at 13.
All replay counts were zero.

The [P6.3c9b implementation history](development-log.md) records a failed
replay preview check. The correction compared all eight retained rows while
keeping replay disabled. A separate forced rejection checked restoration
and retry. Neither incident counts as an observed parent rollback.

## Limits of the comparison

Equal wake counts can conceal different latent work, guard calls and
transient capacity. The parent buffers retained eight labeled rows apiece
even with replay off. Per-arm time and peak memory remain unknown. Inner guards
decided whether to keep proposals. Outer and final scores stayed sealed in
these preflights. The records support work accounting only. Accuracy,
retention, efficiency and independent confirmation require separate evidence.

The [presentation guide](presentation-evidence-routes.md) lists the schedule,
combined and parent preflights under **Later**. Use the [training tables](factor-work-view.md)
to trace decisions and work across all 108 cells. For scores on the same
seeds and arms, use the separate [development tables](factor-scores.md).
