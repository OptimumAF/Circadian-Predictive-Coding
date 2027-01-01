# Which transitions did the actuator replay?

Equal row budgets can give the learner different mixtures of commands and
settings. In the fixed four-phase public-cue schedule, the two fitted
conventional arms each pay for 16 updates on 32 row exposures. Repeating
the current row gives every transition two uses. Taking the latest row
from the other setting spends **all 12 replay reads on three transitions**.

## Derivation from the fixed schedule

The [producer](../../src/adapters/line_actuator_adaptation.py) applies
commands 0, 1, 0, 1 in each phase. A feature at tick *t* receives its label
at *t* + 1. Each successful update takes that current transition and one
second row. The two-slot store retains the latest arrived transition for
each cue. Until B arrives the second slot repeats the current example.

| Phase | Current feature ticks | Replay arm's second source | Exposures to commands 0 / 1 | Exposures to cues A / B |
| --- | --- | --- | ---: | ---: |
| A | 0–3 | Each current row | 4 / 4 | 8 / 0 |
| B | 4–7 | A tick 3, four times | 2 / 6 | 4 / 4 |
| A return | 8–11 | B tick 7, four times | 2 / 6 | 4 / 4 |
| B return | 12–15 | A tick 11, four times | 2 / 6 | 4 / 4 |
| **Total** | **16 transitions** | **12 reads from earlier phases** | **10 / 22** | **20 / 12** |

Tick 3 receives six uses, including two on arrival. Ticks 7 and 11 each
receive five. The current-twice arm consumes 16 rows per command and 16
per cue. These counts follow from the source schedule. They describe the
rows presented to the updater. On this deterministic fixture, both commands
within a setting produce the same signed gain and the public predictor sees
only the cue. Command imbalance alone cannot establish a new causal effect.

The [conventional result](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/538#issuecomment-7394113747)
found a tradeoff between the prior and current gain errors at switches.
Both fitted arms solved both development goals under both cues from the
first B endpoint onward. The [native comparison](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/540#issuecomment-7394260044)
gave every method the same replay indices. All reached 16/16 goals. Active
gating increased magnitude error against neutral gating at every endpoint.
These results support retaining the exposure control. They leave recovery
from a public-cue goal failure and any closed-loop advantage unestablished.

## Reconcile a supplied TRAIN mapping

Call [`audit_actuator_replay(report)`](../../src/app/line_actuator_replay_audit.py)
on an already supplied public-cue mapping. The reader checks each feature
and arrival tick, signed gain, arm roster, second-row identity, replay flag,
reported peak entries, TRAIN work and native example/update counts.
A stale same-sign source can preserve every aggregate count. It still fails
the identity check. An incomplete or inconsistent comparison raises
`ValueError` before returning any arm totals.

- `uses_by_tick[t]` counts both current and second-row appearances of source
  *t*. `replay_ages` counts the consuming tick minus the source tick on
  each opposite-cue read. Duplicate current rows are excluded from ages.
- In each phase, `actions` counts uses by original command. `first_error`
  and `mean_absolute_error` use absolute gain error from recorded TRAIN
  predictions before the corresponding label. A phase starts with its
  first unchanged prediction. Its mean also includes subsequent adaptation.

The reader checks self-consistency of supplied records. It cannot establish
producer identity or certify when a prediction was computed. The two
conventional calibration steps are charged separately. Native optimizer
and inference effort, memory and timing remain separate costs. For actual
goals and the action prefixes that ran, use the
[development reader](../../src/app/line_control_forecast_audit.py) and the
[recorded comparison](line-navigation-world-models.md). No new trials
contributed to this derivation.
