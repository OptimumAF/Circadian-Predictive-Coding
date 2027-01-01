# Inspect one binary TRAIN relaxation

Use [TrainIterationTrace](../src/core/coupled_iteration_trace.py) only for a
separately authorized ordinary TRAIN call. It runs the existing guarded
inference loop once with target-free initialization. It never updates
parameters, advances a stream or grants permission. Do not add this call to
a frozen study or run it alongside a training call as a free diagnostic.

```python
from src.core.coupled_iteration_trace import TrainIterationTrace

trace = TrainIterationTrace()
result = trace.run(
    parameters, features, targets, precisions,
    role="train", max_steps=cap, learning_rate=latent_rate, policy=policy,
)
report = trace.report
```

Supply the same borrowed, quiescent float64 problem as
[bounded inference](coupled-bounded-inference.md). The caller owns data
authorization and external budgets. Use a fresh observer per call. The cap
is 64 proposals, with one initial evaluation and at most one evaluation per
proposal. The scalar report grows with hidden depth and proposal count.
It contains shapes and loss components, so keep it within the TRAIN boundary.

## Read the trace

Step zero is initialization. For each finite evaluation, total energy equals
binary task loss plus the sum of the precision-weighted hidden prediction
penalties. Each penalty is the layer's squared residual sum times its
precision divided by twice the batch size. These residuals compare a hidden
state with its predicted activation. They do not measure input reconstruction
or held-out performance. Task loss can fall while a hidden penalty rises.

Only accepted proposals advance the state. A rejected energy increase keeps
its evaluated components. An invalid proposal can stop before evaluation.
A numerical exception counts as an attempt without a return. Nonfinite
components are omitted. Check both flags, the stop reason and fallback flag.
A complete call can return the last safe state before the minimum step.
A propagated error inside the loop leaves a failed report with no final
diagnostics. Validation or initialization errors before the loop leave no
report. Never retry automatically.

## Compare like work

For fixed steps, disable both tolerances. For bounded stopping declare the
minimum, cap and tolerance before comparison. Hold parameters, input rows,
targets, initialization, layer precisions, dtype and latent rate identical.
Compare only the common accepted prefix. A rejected proposal belongs to cost,
not the accepted trajectory. Charge both arms for initialization, all
attempts, norm checks, energy comparisons and observation overhead. Parameter
checks, updates, elapsed time and accuracy require separate evidence.
[Scripted checks](../tests/test_coupled_iteration_trace.py) use only invented
scalar returns. They establish no training benefit or mixed-precision result.
