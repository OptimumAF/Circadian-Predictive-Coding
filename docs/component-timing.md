# Find the right component timer

For the [NumPy validation baseline](toy-component-profile.md), add
`--profile-components` to an authorized run with the default policy and no
execution budget, state file or checkpoint. On success, read the usual result
from stdout and one JSON timing record from stderr.

Read `experiment.elapsed_ns` for the wall time from dataset construction through
evaluation and report construction. It excludes argument parsing, console
formatting and file output. To see where time went inside that total, check
`data_stages` for generation and splitting, `baseline_calls` for backpropagation
and predictive coding, and `calls` for wake and sleep. A training call includes
its parameter update. Wake also includes latent relaxation. A sleep call with
`performed=false` still took time. Sleep includes topology decisions and replay.
The replay counters describe work, so `replay_elapsed_ns` stays null.

## Choose a narrower boundary

These Python observers cover separate code paths. The toy CLI flag alone
enables only the baseline profile.

| Question | Where to look | What the interval includes |
| --- | --- | --- |
| Was the loader, transfer or backbone expensive? | [Fixed features](matched-feature-timing.md) · `FeatureTiming` | Within `role`, compare `load`, `transfer`, `forward` and `return_cpu`. The last load detects exhaustion. CUDA synchronization can change overlap. |
| How much time went into latent inference and the proposed update? | [Bounded categorical TRAIN](categorical-phase-timing.md) · `CategoricalPhaseTiming` | `relaxation` includes the hidden prior. `proposal` includes gradients, candidate parameters and final diagnostics. Publication falls outside both. |
| What did a guard or rollback cost? | [Scheduled sleep](scheduled-sleep-timing.md) · `ScheduledSleepTiming.apply` | Each due `attempt` contains the stages reached. Inspect `guard_pre` and `guard_post` together, with `snapshot` and `restore` separate. The `core` interval combines replay and topology changes. |
| How much time did saving the report take? | [Local JSON writers](local-result-timing.md) · `ResultWriteTiming` | `writer` includes dataclass conversion when needed, JSON encoding and exclusive file output through close. Physical disk latency remains unknown. |

## Read a partial observation

Keep each inclusive total separate from its nested stages. Adding them counts
the same work twice. For a guarded sleep, add the two guard durations only when
both are available. Report the full attempt separately. These wall intervals include
observer overhead. Individual kernel timings require separate observations.

Keep valid zero durations. A null duration means unavailable, and a missing
stage may never have run. Check the operation outcome and count missing readings
before comparing times. For fixed features, check each stage's `timing_errors`
before using `inclusive_ns`, since an incomplete stage can still have a total.
