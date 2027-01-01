# Read bounded categorical TRAIN phase costs

The [bounded CPU proposal](categorical-bounded-inference.md) can time two
existing calls in the same authorized TRAIN attempt. This option covers
the dense CPU float32 and float64 route. Use a fresh
[CategoricalPhaseTiming](../src/core/categorical_phase_timing.py) for each
direct proposal. Prepare the same validated training arguments as usual.

```python
from src.core.categorical_phase_timing import CategoricalPhaseTiming
from src.core.categorical_pc_inference import bounded_class_weighted_pc_update

timing = CategoricalPhaseTiming(capture_metadata=True)
try:
    result = bounded_class_weighted_pc_update(**train_arguments, timing=timing)
finally:
    admission = timing.metadata()
    intervals = timing.snapshot()
```

Authorization, batch roles, policy, work limits and the surrounding admission
remain the caller's responsibility. Selecting this option creates no additional
TRAIN opportunity. A timer is single-owner and synchronous. The kernel checks
the TRAIN role and policy first, then claims the timer before tensor admission.
Even an input refusal at that point spends the timer. Use the default
`perf_counter_ns` clock for wall intervals. The injectable clock is for
scripted software checks and must be trusted to leave caller state alone.

## Identify the admitted workload

Omit `capture_metadata=True` for intervals alone. The keyword requires a
Boolean and defaults to `False`, which leaves `metadata()` at `None`.
With capture enabled, metadata stays `None` until `_inputs` completes its
Torch checks and `policy.min_steps` fits the inference limit. The collector
then records seven scalars before the proposal's own `require_torch()`
lookup, cloning and the first observed helper.
A later failure preserves them, even if cloning fails and `snapshot()`
is empty. The interval rows keep their original keys.

| Fields | Interpretation |
| --- | --- |
| `batch_rows`, `input_width` | B rows of D features each |
| `hidden_width`, `classes` | H hidden units and C output classes, with weight shapes D × H and H × C |
| `feature_dtype`, `parameter_dtype` | Matching CPU storage types, either `torch.float32` or `torch.float64` |
| `target_dtype` | `torch.int64` for the B class indices |

Each available reading is a fresh dictionary of integers and strings.
Metadata capture takes no clock samples and keeps only scalars. The
surrounding proposal still pays its ordinary admission and copy costs.
Group observations by shape and storage type before comparing intervals.
These fields leave intermediate arithmetic, accumulation precision and
compilation costs unknown. Capture enables neither mixed precision nor
compilation.

## Where each interval starts and ends

| Stage | Measured call | Included work |
| --- | --- | --- |
| `relaxation` | [`_relax`](../src/core/categorical_pc_inference.py) | Initial hidden prior, class factors, initial objective and direction, attempted latent proposals, finite checks, accepted work, convergence and safety decisions |
| `proposal` | [`_finish`](../src/core/categorical_pc_weighted.py) | Fixed-latent partial gradients, candidate parameters, final energy, legacy diagnostic and finite checks |

The first interval includes the prior. The second includes diagnostics and
the final guard. Neither gives a pure operation time for an individual kernel.
The proposal remains detached. Publication, adapter staging, input admission,
owned copies, outer setup, row formatting and process overhead fall outside
the two intervals. The existing learner adapter requests neither interval.
Compare inclusive wall cost separately and charge instrumentation overhead
when a later protocol authorizes a measurement.

## Read a partial snapshot

Each returned dictionary has `stage`, `elapsed_ns` and `raised`. Modifying
the list or a row leaves the observer's next snapshot intact. The observer
records no tensors, labels, objective values or exception payloads.

- An empty list means neither observed helper completed or raised. Admission
  or cloning can fail before the first boundary.
- A failing relaxation leaves one row with `raised=true`. The original failure
  still carries the existing work accounting. A numerical fallback can instead
  return normally, even with zero accepted steps. That path still attempts
  finalization once. Check `used_fallback` and the diagnostic counters.
- A finalization failure keeps both rows. Arithmetic counters can already
  show completed work when a subsequent finite check raises. The stage flag
  describes the helper return, independent of those counters.
- A clock exception, non-native integer, negative tick or reading below the
  previous valid tick makes the affected duration unavailable (`null`). Equal
  ticks produce a valid zero. Keep missing intervals and failed work visible
  in any future comparison. The timer never retries a failed operation.

This observation adds no timing fields to the native diagnostics or work
ledger. It gives no accuracy, speed or hardware comparison on its own.
