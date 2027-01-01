# Profile wake and sleep in the NumPy baseline

The ordinary validation baseline accepts `--profile-components`. An example
invocation for an authorized local run is

```powershell
python -m src.adapters.cli --mode baseline --profile-components
```

The usual result goes to stdout. On success one JSON object goes to stderr.
The option measures the actual baseline invocation, with no separate warmup,
repeated fit or additional data pass. It requires the single validation run
with the default policy and no execution budget, state file or checkpoint.
The comparison and historical train/test routes reject it before training.

## Read the intervals

- `experiment.elapsed_ns` includes dataset construction, all three models,
  scheduling, training, evaluation and report construction. It excludes parsing,
  console formatting and file publication. This inclusive interval also pays
  the instrumentation cost.
- `calls` lists the circadian learner’s nested `wake` and attempted `sleep`
  calls in execution order. Each entry has an epoch and wall time in nanoseconds.
  Use `call_counts` for actual calls. A missed sleep interval has no call.
  A returned sleep with `performed=false` still consumed a call. The existing
  sleep decision timer has a wider boundary that includes runner bookkeeping.
- Each wake includes relaxation and the parameter update. Sleep includes
  topology decisions and replay. The profile reports applied replay updates
  and examples when available. `replay_elapsed_ns` is null because a counter
  cannot determine a duration. Avoid adding nested durations to the experiment.
- `elapsed_ns=null` marks an unavailable or invalid clock boundary.
  `missing_call_intervals` counts such nested calls. A valid zero interval
  means the clock returned equal ticks. A caller using `run_experiment` can
  inspect `component_profile.snapshot()` after a failure to see `raised` and
  partial observations.

## Read shape and precision

The eager CPU reference records the actual training input shape, input dtype,
adaptive input-weight dtype and adaptive hidden width before and after each call.
The first wake has a null `previous_wake_width`. Subsequent wake calls compare
their starting width with the preceding wake’s starting width. This captures
both intervening sleep changes and delayed removals in the previous wake.
Check the sleep widths and split/prune counts too, since two mutations can
cancel in the net width. Recompilation is unavailable in this NumPy path.

Group duration samples by batch rows, width, inference steps and dtype. Compare
the first call after a width change with calls at the same width and workload.
Keep first calls, missing readings and observed counts visible. These intervals
include chemistry, replay and other call-specific work where applicable.
They cannot identify a causal cost of resizing or a change in accuracy.
