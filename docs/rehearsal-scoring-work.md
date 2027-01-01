# Reading work after a rehearsal arm fails

## Wake calls and completed updates

For [#1123](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/1123),
a caller can pass a fresh `WakeCalls()` as `wake_calls` to
[`run_attribution_stream`](../src/app/coupled_attribution.py). Its `attempted`
counter advances once at [wake dispatch](../src/app/learner_step.py),
after the budget admits the update. A refusal before dispatch spends zero.
If the first training call raises, the failed arm records
`wake_attempted_updates=1` and `wake_updates=0`. A stop immediately after
the first commit leaves one of each.

For incomplete [paired](../src/adapters/stream_rehearsal_pilot.py) and
[removal](../src/adapters/stream_removal_confirmation.py) runs,
`known_wake_attempted_updates` counts each arm's reported attempts with
its completed updates as a minimum. An arm without an attempt count
contributes only its completed wake updates. Add
`replay_attempted_updates` once to get `known_native_train_calls`, a lower
bound. The full `native_train_calls` stays null. Only committed updates
enter `total_committed_updates`. `row_exposures_charged` uses eight rows
per completed wake update plus the recorded replay charges. A dispatch
alone establishes neither completion nor row exposure. Successful reports
keep their existing fields. Earlier failures and frozen budgets stand.

## Held-out predictions

[Issue #998](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/998) covers the
final checkpoint predictions in the shared [rehearsal adapter](../src/adapters/stream_rehearsal_pilot.py).
It includes the paired and [removal](../src/adapters/stream_removal_confirmation.py)
callers of the same arm function. A failed arm can spend work before it has
a valid score, or lose its result at an ownership check after scoring.

For future failures with at least one prediction attempt, the run row
contains `failed_score_calls`. Each call counts once per checkpoint and
held-out batch, regardless of batch size.

- `attempted` counts dispatches to the detached scorer. Resolving its
  method and copying its features must succeed before the debit.
- `returned` counts calls that returned normally, before checking the
  budget or calculating a metric. A returned prediction can be unusable.
  A throwing call spends an attempt and has no recorded return.

For example, a second call that raises leaves two attempts and one return.
A budget stop immediately after the second return leaves two of each.
Neither failure supplies a score for comparison. The row stays failed and
the pair withholds its scientific differences. Earlier failures and
unreached slots can lack this field. Missing historical counts remain
unknown.

For paired and removal reports, `known_completed_score_forwards` counts the
reported full-arm calls plus the returned calls from these failed-arm
receipts, once per arm. It is a work lower bound. `final_score_forwards`
and `native_train_calls` stay null when arms are incomplete. Wake, replay,
probe, prediction-row and metric costs are outside the two new counters.

The [scoring boundary](../src/app/coupled_attribution.py) observes only
integer counts. The owner keeps its meter private until an arm stops.
Training sees no score feedback. The separate progress path has different
verification and guard ordering and cannot share this meter. Completed
arms retain the existing receipt format. The [reference choice](stream-rehearsal.md)
and earlier budgets, failures and conclusions stand. This change grants no
study, retry, data access or final-score release.
