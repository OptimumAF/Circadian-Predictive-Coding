# Selecting a fixed controller on development streams

Use [ReferenceSelection](../src/app/reference_selection.py) to compare two to
eight settings of one [reference policy](reference-controllers.md). Declare
the grid order, objective, streams and clock before the first callback. The
existing serving commands keep their fixed defaults.

## Declare the comparison

```python
from src.app.reference_selection import ReferenceSelection
from src.core.controller_objective import ControllerObjective, ControllerProtocol, ControllerStream
from src.core.experience import LogicalClock
from src.core.reference_controller import ReferencePolicy

clock = LogicalClock()
grid = tuple(ReferencePolicy("periodic", period=p) for p in (5, 2, 8))
streams = (
    ControllerStream("a", "controller_train", "training"),
    ControllerStream("b", "controller_validation", "development"),
    ControllerStream("c", "sealed_evaluation", "held-out"),
)
protocol = ControllerProtocol("example", ControllerObjective(), grid[0], streams)
study = ReferenceSelection(protocol, grid, clock)
```

The protocol names the first policy. Supply a tuple of distinct settings.
Only `period` may vary for `periodic`, `drift_threshold` for `drift` or
`reserved_updates` for `budget_aware`. The fixed `no_learning` control
has no tunable field. Stream IDs and source groups must each be distinct.
The clock must start at the protocol's declaration tick.

## Supply trusted local callbacks

Pass a synchronous function accepting `(stream, policy)`. Return a
[`ControllerTrial`](../src/core/controller_objective.py) with those same
declarations in its metadata and complete measured outcomes. Advance the
original clock through completion. The callback start must precede or equal
label arrival, followed by completion at or before the current tick.

```python
from src.core.controller_objective import ControllerMeasures, ControllerTrial, ControllerTrialMetadata


def development_trial(stream, policy):
    # Synthetic ticks and costs illustrate the interface. All three policies tie.
    start = clock.now()
    clock.advance_to(start + 2)
    metadata = ControllerTrialMetadata(stream, policy, start, start + 1, start + 2)
    measures = ControllerMeasures(
        new_before=1, new_after=3, new_count=4,
        old_before=3, old_after=3, old_count=4,
        execution_seconds=1.0, peak_rss_bytes=1024, violations=0, work_complete=True,
    )
    return ControllerTrial(metadata, measures)


receipt = study.select(development_trial)
audit = study.snapshot()
winner = audit["candidates"][audit["selected_index"]]
validation = winner["rows"][1].utility
validation_costs = winner["measures"][1]
```

The example receives periods 5, 2 and 8 on controller TRAIN, then the same
sequence on validation. Period 5 wins the tie. Every candidate on a given
stream must report matching new and old task counts and matching correct
counts before the trial. The two streams may differ.

Selection maximizes validation `utility.value` alone. Exact ties go to the
first declared setting. The [prospective objective](controller-outer-objective.md#fixed-utility)
rewards new-task gain and charges old-task loss, elapsed time, sampled
peak RSS and violations. A higher gain can lose when its measured cost is
larger. Each candidate keeps its own attempts, accepted rows and original
scalar measures. Check all candidates when accounting for tuning work.

## Keep final evaluation separate

Selection freezes all candidates and returns the winner's original receipt.
A separately authorized caller can pass that object once to
`study.evaluate_final(receipt, final_trial)`. Only the winner reaches that
callback. Its returned score is for reporting. The selection stays frozen.
Early calls, copied receipts, altered policies or ticks, repeat access and
reentrant operations fail before the requested callback starts. Keep the
receipt intact through the callback. Changing its tick or protocol during
scoring consumes the attempt and prevents a final score.

An exception during paid work, incorrect metadata, future labels, unknown
costs, incomplete work or unequal development baselines stop the study.
Inspect `study.snapshot()["stopped"]` and each candidate's `attempts`, `rows` and
`measures`. A failed callback can leave an attempt without a score. A
baseline mismatch can leave a scored row in a stopped study. Preserve the
caller’s failure and cost records. The selector provides no retry after
paid failure.

The caller owns access controls, source separation, learner isolation,
timing and cost collection. Matching metadata and counts alone cannot
prove that task identities match or that callbacks respect label boundaries.
The receipt belongs to one selector in one process. Use `study.snapshot()`
to copy evidence. A shallow copy of the live selector would share the same
paid trials, so the selector refuses copying. Authority to read a
held-out source, publish an actor or launch a study remains external.
The [synthetic checks](../tests/test_reference_selection.py) cover ordering
and refusal behavior. The [binary shift comparison](controller-shift.md)
uses these checks to pair a learned chooser with a validation-selected
periodic reference across eight conditions. Its scripted controls verify
the procedure. Measured utility needs a separate study.
