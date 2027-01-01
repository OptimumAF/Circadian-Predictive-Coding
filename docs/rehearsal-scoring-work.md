# Reading held-out work after a rehearsal arm fails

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
