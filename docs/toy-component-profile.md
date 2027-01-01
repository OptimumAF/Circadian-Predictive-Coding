# Profile data preparation, wake and sleep in the NumPy baseline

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
- `data_stages` records `generate` for the two-cluster dataset and `split`
  for the training/validation partition, in call order. Each row holds
  `stage`, `elapsed_ns` and `raised`. Split time includes the splitter's
  role and hash work. Copying the returned hashes into the report happens
  outside that interval. A generation failure leaves only the first row.
  The profile stores no examples. Earlier profiles omit this field.
- `baseline_calls` lists each `backprop` and `predictive_coding` training
  call in configured order, with `stage`, one-based `epoch`, `elapsed_ns` and
  `raised`. Each interval covers one complete `train_epoch`, including the
  learner's validation and parameter updates. Predictive coding also includes
  latent relaxation. The runner appends the returned loss or energy afterward.
  `baseline_counts` includes attempts that raised. `missing_baseline_intervals`
  counts unavailable durations in this list. Earlier profiles omit these fields.
- `calls` lists the circadian learner’s nested `wake` and attempted `sleep`
  calls in execution order. Each entry has an epoch and wall time in nanoseconds.
  Use `call_counts` for actual calls. A missed sleep interval has no call.
  A returned sleep with `performed=false` still consumed a call. The existing
  sleep decision timer has a wider boundary that includes runner bookkeeping.
- Each wake includes relaxation and the parameter update. Sleep includes
  topology decisions and replay. Avoid adding nested durations to the
  experiment.
- `elapsed_ns=null` marks an unavailable or invalid clock boundary.
  `missing_call_intervals` counts such wake and sleep calls. A valid zero
  means the clock returned equal ticks. A caller using `run_experiment` can
  inspect `component_profile.snapshot()` after a failure to see `raised` and
  partial observations. Each snapshot copies its nested phase rows.

## Read a wake call

Find a `stage="wake"` entry in `calls`. Its inclusive `elapsed_ns` covers
the circadian model's entire `train_epoch`. Read `wake_phases` in order.
Each completed or failed phase has `stage`, `elapsed_ns` and `raised`.

| Stage | Where it starts | What it includes |
| --- | --- | --- |
| `relaxation` | Before the first hidden forward pass | Earlier hidden layers, hidden prior, state initialization and every latent inference iteration |
| `update` | Before the final output calculation after inference | Final errors and energy, gradients, adaptive changes, proposals, finite checks, cooldown decay and parameter copies |
| `bookkeeping` | Before recording hidden activity | Traffic, epoch and example counts, neuron ages, energy history and saving the replay snapshot |

Validation, backup for pending removals and prune decay precede the first phase.
The model identifies removed units and builds the return value after the last
phase. The outer wake time includes those costs and the timing overhead.
Replay training during sleep belongs to the enclosing `replay` phase.

Four clock readings bracket all three phases. Consecutive phases share a
boundary. For example, a bad tick between relaxation and update leaves both
durations null. Bookkeeping can still have a valid duration. Inspect each
row directly since `missing_call_intervals` counts only whole calls.

With timing enabled, a failure before relaxation leaves `wake_phases=[]`.
If an update fails, the snapshot contains the completed `relaxation` and
an `update` with `raised=true`. Bookkeeping is absent. The last interval
includes any restoration inside the training step. Check the outer `raised`
flag too, since the call can fail after phase recording ends. Profiles
predating this observer, including #874, have no wake breakdown.

## Read a sleep call

Find a `stage="sleep"` entry in `calls`. Its `elapsed_ns` covers the entire
native call, including observer overhead. Under `sleep_phases`, read the
methods that returned or raised in call order. Each row has `stage`,
`elapsed_ns` and `raised`. A method can return without changing the model.
Earlier profiles, including the frozen #874 record, lack these phase rows.
Their null `replay_elapsed_ns` gives no separate replay measurement.

| Stage | Native call | Scope |
| --- | --- | --- |
| `split` | `_split_neurons` | Apply the selected splits. An empty selection can return immediately. |
| `prune` | `_schedule_or_prune` | Remove now or mark for later removal. Subsequent wake decay falls outside sleep. |
| `homeostasis` | `_apply_homeostatic_downscaling` | Apply enabled downscaling and target norm adjustments. |
| `replay` | `_run_replay_consolidation` | Include training and any snapshot selection inside the call. A replay cap moves planning before this interval. |

The enclosing sleep also covers index selection, width checks, state backup,
lineage bookkeeping, chemical reset, post-state checks and any rollback.
These costs fall outside the four intervals. A skip or early refusal leaves
an empty list. In component mode, disabling homeostasis or replay omits that
call. Split and prune can still appear with empty selections at zero budget.

`replay_elapsed_ns` copies the duration of a returned replay call, even when
it applied zero updates. It is null if replay never ran, raised or lacked a
valid interval. Check `replay_updates` and `replay_examples` for applied work
when telemetry is available.

A failed phase can have a valid interval and `raised=true`. After a failure,
the snapshot keeps the reached phases even when the model rolls back. Check
the enclosing call's `raised` flag before interpreting a change as committed.

## Choose the observation clock

The CLI uses `perf_counter_ns`. Passing just a custom experiment clock to
`ToyComponentProfile` preserves the outer tick sequence. The snapshot shows
`baseline_clock=null`, `sleep_clock=null` and `wake_clock=null`. Ordinary learner
durations are unavailable and both phase lists are empty. Supply a separate
`baseline_clock=`, `sleep_clock=` or `wake_clock=` to time the corresponding
path. A custom source appears as `injected_ns`.

Direct callers can pass a fresh timer as the keyword `phase_timing=` and
inspect its `snapshot()` even after a failure. Use
[WakePhaseTiming](../src/core/wake_phase_timing.py) for `train_epoch` and
[SleepPhaseTiming](../src/core/sleep_phase_timing.py) for `sleep_event`.
The model checks the exact timer type before claiming it. Each attempt
consumes its timer, including a validation failure or a skip. Reuse raises
`ValueError`. The profiled wrapper supplies its own timer for each enabled
path and rejects a conflicting `phase_timing=` before recording a call.

Use a trusted synchronous clock returning nonnegative Python integers in
nanoseconds. An ordinary clock exception, boolean, invalid type or backwards
tick invalidates that boundary. Each timer compares the next reading with
the last valid tick in that attempt. Equal readings give a valid zero.

## Profile requested files

With `--profile-components`, requesting `--json-result` or `--resolved-config`
adds `artifact_writes` to the stderr JSON. Without file requests the field is
absent. The CLI attempts the result first, then the separate configuration,
then emits the profile and prints the usual stdout summary. A broken stderr
can therefore leave files already written.

Each row identifies its `destination` as `result` or `config`. Its inclusive
`writer` and nested `stages` carry `stage`, `elapsed_ns` and `raised`. The result
starts with `convert`, including the resolved settings. The separate config
is already prepared. Both use `encode` for JSON and `file` for exclusive open,
write and close. A successful close gives no durability guarantee. These
[writer intervals](local-result-timing.md) use a separate `perf_counter_ns`
clock outside `experiment`. Count each writer total once. A missing duration
is null. The rows contain only labels and observations.

On a writer error the CLI stops and tries to report the attempted writes and
reached stages before propagating the original error. Earlier files can remain.
An existing destination rejected during preflight produces no write interval.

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

## One observed change from four to six hidden units

The first wake at width six took **0.4354 ms**. The next three took
0.3939, 0.4057 and 0.3995 ms. The first call in the whole run was much
longer at 8.1976 ms. A single sequence cannot separate the effect of the
width change from startup, host scheduling or changes in the learner.

The [frozen invocation](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/874#issuecomment-8277187246)
ran once on Windows x64 10.0.26300 with CPython 3.11.0, NumPy 2.4.6 and
the three math thread settings at one. The preset used 40 synthetic points,
seed 861017 and the validation protocol. Each observed wake took a 28 × 2
float64 array, used 25 inference steps and kept its input-weight dtype
at float64. Sleep at epoch 3 split two units. Neither sleep pruned a unit.
Both returned one replay update over 28 examples each.

| Epoch | Wake width | Wake ms | Sleep widths | Sleep ms |
|---|---:|---:|---|---:|
| 1 | 4 | 8.1976 | No call | — |
| 2 | 4 | 0.5629 | No call | — |
| 3 | 4 | 0.4018 | 4 → 6 | 0.6814 |
| 4 | 6 | 0.4354 | No call | — |
| 5 | 6 | 0.3939 | No call | — |
| 6 | 6 | 0.4057 | 6 → 6 | 0.6169 |
| 7 | 6 | 0.3995 | No call | — |

All nine intervals were positive and complete. The seven wakes totaled
10.7968 ms and two sleeps 1.2983 ms inside a 27.3116 ms experiment.
The remaining 15.2165 ms includes work by the other models and experiment
overhead. The schedule accounts for 21 ordinary updates across three
models plus two replays, 644 training row exposures and at most 354
latent iterations. Only the circadian calls above were individually timed.
The experiment cannot attribute time to replay alone, compilation,
transfer or individual kernels. The next useful comparison needs separate
accounting for those components where they apply.

The 30 s watchdog observed 910.3584 ms plus 0.0861 ms of cleanup,
exit 0 and zero active processes. Both captures together used 4,445 bytes
of the 1 MiB allowance. The profile was checked as one strict JSON object.
The ordinary result stayed opaque. Its size and digest were the only
checks on that file. No scores were used.

The source was `193c4fb71cd0c2d08d2f9c3fe4ca386b16eeefe9`.
Retained evidence under `D:/Dev/_Temp/circadian-491-resume` has the following identities.

| File | Bytes | SHA-256 |
|---|---:|---|
| `toy-874/profile.json` | 2,741 | `67e547b6dbf3cdc17b0a63ce06ea6c614d6b2905f92f036db2cbdf43b129e856` |
| `toy-874/result.bin` | 1,704 | `f3d3915695cb8393a73696da7b32d0ccfdb80a3de8ee21b13d5b619899ce80bc` |
| `toy-874-host.json` | 238 | `322aa3d0fa6023c94ab7c11ecac9060caeaee5f58966513a76e77961bfcdb037` |
