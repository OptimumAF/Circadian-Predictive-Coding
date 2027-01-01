# Inspect a scheduled NumPy sleep attempt

Use `ScheduledSleepTiming.apply` at the shared continual runner's internal
`_apply_scheduled_sleep` boundary. It forwards the runner's keyword arguments
through a model adapter so the original runner makes every decision. Keeping
the adapter in a separate file preserves historical source bindings and
leaves ordinary training free of observer calls. Use one collector per bounded
sequence, including its retries. Records stay in memory outside the model,
sleep event and checkpoint formats.

```python
from src.app.scheduled_sleep_timing import ScheduledSleepTiming

timing = ScheduledSleepTiming()
try:
    counts = timing.apply(**sleep_arguments)
finally:
    for record in timing.attempts:
        print(record.global_epoch, record.attempt, record.stages)
```

Use the runner's existing arguments and guard role. A missed schedule produces
no timing record. A retry appends another record at the same global epoch.
The inclusive `attempt` spans the first snapshot or unguarded core call
through the runner's return or exception, including callback costs and
instrumentation. Its nested stages appear in call order.

| Stage | Work |
| --- | --- |
| `snapshot` | Copy the guarded model before scoring |
| `guard_pre` | Score the inner guard before the proposal |
| `core` | Call the model's sleep routine, including any internal replay |
| `guard_post` | Score the inner guard after the proposal |
| `restore` | Restore the saved model after rejection or failure |

Read each `elapsed_ns` as a wall-clock interval measured by
`perf_counter_ns`. Keep the inclusive attempt separate from its nested
durations. Sum the two guard durations when both are available.
The remaining time also covers scheduling bookkeeping and event handling.

## Separate replay from structural work

To see which native methods ran inside `core`, replace the constructor in
the example with `timing = ScheduledSleepTiming(profile_phases=True)`.
Pass the runner arguments by keyword to `apply`. Inspect each record in the
`finally` block, including attempts that raised.

```python
for record in timing.attempts:
    print(record.global_epoch, record.attempt.raised)
    for phase in record.phases:
        print(phase.stage, phase.elapsed_ns, phase.raised)
```

With profiling enabled, each native sleep call gets a fresh `SleepPhaseTiming`.
The immutable `phases` tuple lists the [methods reached](toy-component-profile.md#read-a-sleep-call)
in order. Compare `replay` with `split` and `prune` separately. A split can
receive an empty selection, a prune can schedule work for later and replay
can apply zero updates. Read `homeostasis` separately when enabled. Check
event counters for the amount of work.

The default collector leaves `phases` empty and forwards the original
keywords without extra clock reads. With profiling enabled, an empty tuple
can mean `guard_pre` failed before `core`, or that `core` returned early.
Check `record.stages` to distinguish these paths. A failed method keeps its
interval and the preceding phases. A later guard rejection can restore the
model even when every phase returned normally. Each retry starts fresh.

Each reached phase adds two reads of the same nanosecond clock. Valid ticks
must be nondecreasing across all boundaries in one attempt, including the
transitions into and out of phases. A bad phase endpoint can leave its
duration missing while both enclosing durations remain valid. Both `core`
and `attempt` already include the phases and observer overhead. The core
also covers selection, internal backup, bookkeeping and any internal
rollback. Keep the runner's outer `restore` separate. Earlier timings,
including the frozen #874 profile, supply no retrospective phase breakdown.

## Read failures and missing times

Each interval's `raised` flag describes the observed call. A guard returning
a nonfinite score completes its call, then validation fails the attempt.
A successful rollback returns normally. Read the existing event outcome for
the guard decision and retained work. A missing stage means the call never ran.
An ordinary clock exception, a decreasing tick within an attempt, a noninteger
or a negative tick leaves the affected interval's duration as `None`.
This preserves training outcomes and partial observations. Exclude incomplete
intervals from cost comparisons and report the missing count.

Run scripted checks with
`python -m pytest -q tests/test_scheduled_sleep_timing.py tests/test_sleep_schedule.py`.
