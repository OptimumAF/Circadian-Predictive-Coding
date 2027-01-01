# Which ticket costs can these five arms support?

A frozen model still receives every correction in this development procedure.
At 12 label arrivals with six rows each, `no_learning` pays for 72 prediction
rows, 72 feedback rows and 13 controller selections. It applies zero optimizer
updates and leaves all 12 packets unapplied. Counting optimizer rows as the
number of labels would erase this work.

The [serving loop](../scripts/run_bp_ticket_serving.py) records label
arrivals before selection. The [comparison driver](../scripts/ticket_controller_comparison.py)
then freezes the five candidates before opening their
[development readouts](../scripts/ticket_workflow_native.py).

## Use the accounting projection

Call the [pure projection](../src/app/phase_matched_policy_costs.py) on an
in-memory metadata dictionary from the [original five-arm contract](phase-matched-controllers.md).
It accepts integer opportunity keys or their JSON string equivalents. Keep
the returned summaries local. The function has no reader, writer or learner.

```python
from src.app.phase_matched_policy_costs import ticket_policy_cost_coverage

coverage = ticket_policy_cost_coverage(report)
for arm in coverage["arms"]:
    print(arm["mode"], arm["feedback_rows"], arm["optimizer_row_exposures"],
          arm["unapplied_packets"], arm["readout_prediction_calls"])
```

A missing arm, inconsistent counter, unresolved paid return, wrong source or
declared fit, missing phase, wrong development slot or inconsistent callback
measurement raises `ValueError` for the cohort. The check matches declared
source and fit hashes and the fitted arm against the declared chooser. It
cannot authenticate original bytes, certify model identity from tensors,
reconstruct hidden work or validate task success. It reads accounting
metadata and omits examples, traces, states and scores from its output.

## Interpret each row

- **Access.** Every arm has the same 12 delayed TRAIN packets through
  opportunity 12. Feedback belongs to the fixed actor. The 72 predictions
  and 72 feedback rows describe two operations on the same stream. Repeated
  tasks and reusing the stream across arms prevent a count of distinct
  human corrections.
- **Training.** Each receipt accounts for one update and six optimizer row
  exposures. The projection checks receipt identity, arrival and application
  order against the phase clocks and native counters. It keeps pending
  packets in packet units. The fixed source (96 updates, 576 rows) and the
  fitted chooser's historical training (16 updates, 96 rows) appear separately
  from callback work. Exact chooser overhead is inseparable from the source
  study, which also paid for applications.
- **Development.** Readouts retain all 15 episodes at opportunities 0, 4,
  8 and 12, with versions v1, v1, v2 and v2. The counts include retries and
  the revocation case. The projection reconciles paid predictor calls with
  completed sandbox dispatches. These are workflow steps, never human
  handling or external ticket actions.
- **Time and memory.** The original trial callback and development readout
  have separate wall seconds and sampled process RSS peaks in bytes. Combined
  wall adds those intervals. Combined RSS uses their maximum. Process
  initialization, fixed order, shared runtime state and sampling affect
  both measurements. The original callback includes setup. Shared driver
  overhead stays outside the arm. The original negative utilities and
  failed v1 invoice remain in the [preserved comparison](phase-matched-controllers.md#observed-result).

The `unavailable` fields stay null for human correction counts, operator
seconds, CPU/GPU seconds, compute charges, end-to-end latency, downtime,
actual incumbent and all-in cost. The projection produces no savings or rank.

## What remains open under R8.4

The periodic arm schedules one eligible update at a time with zero replay.
The [joint rehearsal comparison](model-card.md#which-baseline-to-beat)
uses a different exposure schedule. The [memory comparison](native-memory-comparison.md)
uses a separate demonstration and retrieval protocol. The
[live serving trace](live-ticket-serving.md) times predictor calls with a
different workload. Pooling these receipts would assign costs to unrelated
arms and lose the common opportunity clock.

A comparison to an actual workflow still requires an identified incumbent
and comparable measurements for the same work, label provenance and service
boundary. The five arms alone cannot establish customer fit or deployment
cost. [Literal controls](../tests/test_phase_matched_policy_costs.py) check
only software accounting. Their temporary counters and timing values are
fixture inputs with no measured task outcomes.
