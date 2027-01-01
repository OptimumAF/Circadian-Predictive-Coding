# Find the right component timer

For the [NumPy validation baseline](toy-component-profile.md), add
`--profile-components` to an authorized run with the default policy and no
execution budget, state file or checkpoint. On success, read the usual result
from stdout and one JSON timing record from stderr.

Read `experiment.elapsed_ns` for the wall time from dataset construction through
evaluation and report construction. It excludes argument parsing, console
formatting and file output. To see where time went inside that total, check
`data_stages` for generation and splitting, `baseline_calls` for backpropagation
and predictive coding, and `calls` for wake and sleep. Expand a
[wake call](toy-component-profile.md#read-a-wake-call) to see `wake_phases`.
Its inclusive time also covers validation and prune preparation. A sleep call
with `performed=false` still took time. For topology changes or replay, expand the
[sleep call](toy-component-profile.md#read-a-sleep-call) under `calls`.
Its `sleep_phases` show the methods reached. The `replay_elapsed_ns` field
copies a returned replay interval. Keep this value separate from the update
count and from the inclusive sleep duration.

If you request [a result or resolved configuration](toy-component-profile.md#profile-requested-files)
with `--json-result` or `--resolved-config`, check `artifact_writes` on stderr.
The CLI attempts the result first. Each writer is timed separately after the
experiment. With no file request the profile omits this field.

## Choose a narrower boundary

These Python observers cover separate code paths. The toy CLI flag alone
enables only the baseline profile.

| Question | Where to look | What the interval includes |
| --- | --- | --- |
| Which part of a wake took time? | [NumPy wake phases](toy-component-profile.md#read-a-wake-call) · `WakePhaseTiming` | `relaxation` includes the hidden prior and inference loop. `update` includes the final prediction and parameter copies. `bookkeeping` includes replay storage. |
| Which native sleep calls ran? | [NumPy sleep phases](toy-component-profile.md#read-a-sleep-call) · `SleepPhaseTiming` | Read `split`, `prune`, `homeostasis` and `replay` in order. A prune can schedule later work. Use `raised` on both the phase and its enclosing sleep to check completion. |
| Was the loader, transfer or backbone expensive? | [Fixed features](matched-feature-timing.md) · `FeatureTiming` | Within `role`, compare `load`, `transfer`, `forward` and `return_cpu`. The last load detects exhaustion. CUDA synchronization can change overlap. |
| How much time went into latent inference and the proposed update? | [Bounded categorical TRAIN](categorical-phase-timing.md) · `CategoricalPhaseTiming` | `relaxation` includes the hidden prior. `proposal` includes gradients, candidate parameters and final diagnostics. Publication falls outside both. |
| How long did replay training take? | [Continuous replay](continuous-replay.md#time-the-replay-learner-call) · `profile_replay=True` | With a replay plan, pair `replay_timing.intervals` with scheduled events. Each attempted `train_batch` starts after the exposure charge. The runner’s `elapsed_seconds` already includes the call. |
| How much time did the sleep guard and rollback take? | [Scheduled sleep](scheduled-sleep-timing.md) · `ScheduledSleepTiming.apply` | Inspect `guard_pre` and `guard_post` together, with `snapshot` and `restore` separate. To [compare replay with structural work](scheduled-sleep-timing.md#separate-replay-from-structural-work), set `profile_phases=True` on the collector. The `core` interval already includes those phases. |
| How long did promotion evaluation take? | [Promotion guard](promotion-guard-timing.md) · `GuardEvaluationObservation` | The first `evaluate` call includes checks, copies, predictions, scoring and the decision. The policy uses the slower candidate prediction in seconds, including its output copy. A refusal can return normally. |
| How much time did saving the report take? | [Local JSON writers](local-result-timing.md) · `ResultWriteTiming` | `writer` includes dataclass conversion when needed, JSON encoding and exclusive file output through close. Physical disk latency remains unknown. |

## Read a partial observation

Keep each inclusive total separate from its nested stages. Adding them counts
the same work twice. For a guarded sleep, add the two guard durations only when
both are available. Report the full attempt separately. These wall intervals include
observer overhead. Individual kernel timings require separate observations.

Keep valid zero durations. A null duration means unavailable, and a missing
stage may never have run. Check the operation outcome and count missing readings
before comparing times. In continuous replay, `attempted=false` means the
learner call never ran. A returned call can still fail publication.
For fixed features, check each stage's `timing_errors`
before using `inclusive_ns`, since an incomplete stage can still have a total.
