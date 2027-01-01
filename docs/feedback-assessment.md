# Check a candidate every eight committed packets
A wrapper can flip a refusal to `True` at packet 512. There is no next guard
to detect the change. The check compares each `report.decision.accepted` with
the corresponding `cycle.guards.verdicts` entry and the final verdict with
`cycle.guards.recommendation`. The flipped verdict raises even with all
512 receipts and 64 reports present. Preserve charges and never retry.

Use the original objects and trusted immutable evidence in one process.
The check reads live gate and budget accounting. It accepts no imported
reports, makes no predictions and never serializes model state. The caller
remains responsible for snapshot provenance and honest clocks. Agreement
cannot authenticate the observations or establish model quality.
Use [FeedbackAssessment](../scripts/feedback_assessment.py) as the guard of
one [512-packet cycle](guarded-feedback-cycle.md). It keeps the evidence
for each decision, even when a later clock check stops the writer.

## Bind the callback directly

```python
from scripts.feedback_assessment import FeedbackAssessment
from scripts.feedback_packet_cycle import GuardedCycle

assessment = FeedbackAssessment(
    cycle=lambda: cycle, actor=actor, candidate=candidate,
    build=build, state_valid=state_valid, clock=clock,
)
cycle = GuardedCycle(
    origin_ns=origin_ns, deadline_ns=deadline_ns, now_ns=now_ns,
    wait_until=wait_until, cancelled=cancelled, gate=gate,
    budget=budget, train=train, guard=assessment,
)
receipts = cycle.run(observe, arrive)
```

The closure resolves at the first guard and must always return this same
cycle. Only the active callback thread may assess its scheduled number.
Keep both objects private to one owner. Supply trusted, detached local
[snapshots](../src/core/actor_ports.py) and a synchronous
factory that builds an independent restorable predictor on each call.
State validation and the provenance of those snapshots belong to the caller.
The digest uses [local serialization](../src/adapters/promotion_rejection_demo.py).
Never load untrusted state.

At construction, bind `VersionedState("pilot-base", state)`. The actor digest
must stay fixed. At packet `n` supply
`CandidateState("pilot-base", "pilot-new", snapshot, n, 0, 0)` from
`candidate(n)`. This requires exactly `n` completed wake updates and zero
consolidation attempts or completions. The callback checks snapshot digests
again after evaluation. A stale revision stops before prediction.

## Read the decision at packet 8

The [prefix check](../scripts/feedback_guard_prefix.py) reconciles the
ordered TRAIN identities, admission and receipt timings through packet 8.
If serving defers the poll at logical tick 172, the label stays at 172.
Suppose the allowed second poll commits at 176. The report uses
176 as `assessed_at`. Both [two-row batches](../scripts/scheduled_feedback_window.py)
have role `inner_guard` and keys disjoint from training and each other.

The [evaluator](../src/app/promotion_guard_evaluation.py) calls the actor
then candidate on the new rows, then the same pair on the old rows.
Each return must be a plain `numpy.ndarray` with dtype `float64`, shape
`(2, 1)` and two finite probabilities in [0, 1].
Under the [existing policy](../src/adapters/native_wake_publication.py),
candidate utility (one minus Brier loss) must reach 0.5 on new rows and
match or exceed the actor on each task. Candidate calls may take at most
60 ms each. Serialized candidate state may occupy up to 64 KiB. The
evaluator also checks numerical validity and allowed actions.

A measured refusal keeps its reasons. Packet 16 can pass after packet 8
fails the old-task threshold. Both reports survive. Neither authorizes
serving changes.

## Reconcile even on failure

- `assessment.attempted` counts [prediction dispatches](../scripts/feedback_guard_probes.py).
  At packet 8, a third prediction that raises leaves three attempts and
  two returns.
  A malformed third return leaves three of each. Neither produces a report.
  Missing cost or timing stays unknown. The ceiling is 256 calls.
- `assessment.reports` holds completed reports in order. `clock` supplies
  monotonic seconds for prediction timing. The writer separately checks
  cancellation, its nanosecond deadline and ownership before and after the
  callback. A late callback can leave a complete report and a boolean
  without a new `checked_ns` stamp.

## Check completion after a normal return

Keep the exact tuple from `cycle.run` above. While the same writer still
owns the gate and budget, call the opt-in check on its original assessment.

```python
recommended = assessment.require_completion(cycle, receipts)
```

- **`True`** means the records agree and packet 512 recommends the candidate.
- **`False`** means the records agree and packet 512 refused. Read
  `assessment.reports[-1].decision.reasons` for the measured limits.
- **An exception** prevents credit. Preserve `cycle.work`, `cycle.guards`
  and the assessment counters and reports. A mismatch raises `ValueError`.
  An active or failed assessment can raise `RuntimeError`.

A different writer or an equal tuple rebuilt from a list fails. Reentry
invalidates the original return even if a callback catches the nested error.
Check only after a successful return, never from a guard.

The [completion check](../scripts/feedback_completion.py) reconciles all
512 updates, their charges, 256 attempted and returned predictions and
64 checked guards. Each stamp must fall at or after the matching poll return,
before the deadline and no later than the next observation wake if present.
The [report check](../scripts/feedback_report_check.py) verifies each revision,
actor digest, ordered training keys, logical assessment tick, guard identities
and policy. It recomputes the decision from the recorded evidence.

A wrapper can flip a refusal to `True` at packet 512. There is no next guard
to detect the change. The check compares each `report.decision.accepted` with
the corresponding `cycle.guards.verdicts` entry and the final verdict with
`cycle.guards.recommendation`. The flipped verdict raises even with all
512 receipts and 64 reports present. Keep all charges and never retry.

Use the original objects and trusted immutable evidence in one process.
The check reads live gate and budget accounting. It accepts no imported
reports, makes no predictions and never serializes model state. The caller
remains responsible for snapshot provenance and honest clocks. Agreement
cannot authenticate the observations or establish model quality.

This check issues no ticket and performs no publication. The
[recorded attempt](long-feedback-measurement.md) stays spent.
