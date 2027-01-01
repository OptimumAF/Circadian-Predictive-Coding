# A genuine neutral control for coupled CPC (R1.3)

`CoupledCircadianPredictiveCodingNetwork` adds the existing basic circadian
activity-trace gate to the opt-in [coupled PC learner](coupled-predictive-coding.md).
It shares all-latent inference, energy partials, initialization and candidate
validation with that learner. The legacy PC/CPC implementations are separate.

## Actual wake behavior

For the final hidden layer only, compute prospective chemistry from the final
inferred latent and then the plasticity gate:

```text
c_new = chemical_decay * c_old
        + chemical_buildup_rate * mean_rows(abs(z_last))
g     = clip(exp(-plasticity_sensitivity * c_new), min_plasticity, 1)
```

Chemistry starts at zero and remains a finite nonnegative vector of final hidden
width. Default basic settings are decay `0.995`, buildup `0.02`, sensitivity
`0.7`, and floor `0.2`. They preserve the basic legacy formula's interpretation,
not a claim of complete legacy-algorithm equivalence. A dedicated frozen
`CoupledCircadianConfig` contains exactly these supported settings; it does not
silently accept the legacy configuration's unsupported feature flags.

Use `g` to multiply columns of the last hidden weight gradient, the corresponding
hidden bias gradient, and rows of the output weight gradient. Earlier hidden
gradients and the output bias gradient are unchanged. The shared energy and
latent inference are unchanged. Gated weight updates are diagonal preconditioned
steps using these partials, not a claim that the chemistry is differentiated as
part of the static energy.

The new trace, gates, complete candidate parameters and candidate coupled energy
must all validate before parameters, chemistry or the completed-wake count change.
Errors retain all prior model state. This is synchronous single-owner failure
atomicity, not a thread-safe serving or hard resource-allocation guarantee.

The exponential may safely saturate to zero for a large negative exponent before
clipping to the positive floor; a nonfinite chemistry vector itself is refused.
Configuration accepts native finite numbers, excludes booleans, and bounds decay
to `[0,1]`, buildup and sensitivity to `[0,1e6]`, and floor to `[1e-6,1]`.

## Neutral preset

```python
import numpy as np
from src.core.coupled_predictive_coding import CoupledPredictiveCodingNetwork
from src.core.coupled_circadian_predictive_coding import (
    CoupledCircadianConfig, CoupledCircadianPredictiveCodingNetwork,
)

x = np.array([[0.3, -0.2], [-0.5, 0.4]], dtype=np.float64)
y = np.array([[1.0], [0.0]], dtype=np.float64)
pc = CoupledPredictiveCodingNetwork(2, (3, 2), seed=23)
cpc = CoupledCircadianPredictiveCodingNetwork(
    2, (3, 2), seed=23, config=CoupledCircadianConfig.matched_pc_control(),
)
pc_result = pc.train_epoch(x, y, 0.03, 3, 0.1)
cpc_result = cpc.train_epoch(x, y, 0.03, 3, 0.1)
assert pc_result == cpc_result
np.testing.assert_array_equal(pc.predict_proba(x), cpc.predict_proba(x))
assert np.any(cpc.get_chemical_state() > 0)
np.testing.assert_array_equal(cpc.get_plasticity_state(), np.ones(2))
```

`matched_pc_control()` sets the plasticity floor to exactly one. Chemistry still
updates through the real wake path, but every gate is one. This makes initialized
parameters, repeated wake parameters, energy values/identifiers and predictions
match the ordinary coupled PC reference exactly under matched seeds, topology,
precisions, batches and rates. Internal chemistry/counters are extra CPC state,
so the complete model objects are not asserted identical.

The independent test also uses an active gate and verifies the intended update
scaling; a no-op alias would fail this control. This is a functional control,
not evidence that nonneutral gates improve learning. Extra chemistry computation
is not automatically compute-matched; studies must account for its overhead.

## What the deeper gate comparison holds fixed

In [the #685 comparison](coupled-attribution.md#matching-dense-training-work-on-aba),
the cleanest way to isolate the gate is to compare **two CPC arms**.
Both compute the chemistry and apply the gates. The neutral arm clips
plasticity to one. The active arm lowers the floor to 0.2. Both keep decay
0.995, buildup 0.02 and sensitivity 0.7. Ordinary PC supplies a separate
parity check and has no chemistry state.

### What the source establishes

In [the runner](../scripts/run_coupled_dense_work.py), `_evaluate` creates one
parameter snapshot per seed and passes the same read-only batch tuple to all
arms. `_new_model` allocates a fresh CPC learner for each gate setting.
Restoring parameters copies each matrix. Before training, `_train` checks the
snapshot digest. Each 2 → 12 → 8 → 1 learner starts with 149 weight and bias scalars,
eight zero chemical values, eight unit gates and a zero wake count. Each uses
unit precisions, a rate of 0.03 and four simultaneous latent steps at 0.2.
The two arms differ only in their initial plasticity floor setting. Their
learned parameters and activities can then diverge.

The [wake update](../src/core/coupled_circadian_predictive_coding.py) computes
the mean absolute last-layer activity, updates the trace, exponentiates and
clips the gate, scales the gradients and validates the candidate in each arm.
The floor changes the value passed to the clip. Both arms pay for that call
even when all gates equal one.

| Successful training work per seed and arm | Per wake | Across A/B/A |
| --- | ---: | ---: |
| Training row uses | 8 | 144 |
| Dense MACs | 18,240 | 328,320 |
| Last-layer entries used for activity | 8 × 8 | 1,152 |
| Chemical values updated, exponentiated and clipped | 8 | 144 |
| Gradient entries multiplied by gates | 12 × 8 + 8 + 8 | 2,016 |

The last line covers the incoming matrix, its biases and the outgoing matrix.
These counts describe the shapes of the operations. Keep them separate from
dense MACs. They establish no equality of elapsed time, memory traffic, peak
RSS or aggregate cost.

### What the software check establishes

From a source checkout run `python -B -m scripts.check_coupled_gate_contract`.
It reads configuration, integer formulas and the four reviewed source files.
It checks all six symbolic arm schedules over three seeds. Batch identifiers
stand for ordered features and targets. Each control gets six A, six B and
six new A batches, once each. Checkpoints at 6, 12 and 18 completed updates
must match the declared work. A missing or repeated arm, reordered batch,
changed gate recipe, adaptive stop, uncommitted wake or missing gate operation
invalidates the fixture. The [tests](../tests/test_coupled_gate_contract.py)
exercise refusals with altered tokens and counters.

The [source review](../scripts/check_coupled_gate_contract.py) uses LF-normalized
file hashes at `47221127` after the [late-failure fix](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/762).
That fix withholds incomplete scores. The original comparison used
`1b26e35f`. Preserve the original protocol and source identity. Any change to
the reviewed files requires checking the bindings again. The check constructs
no learner, examples or scores. A shared identifier in a fixture cannot prove
byte identity, private ownership or actual work during a historical run.

### What the published result establishes

The [reported comparison](coupled-attribution.md#outcome) retained identical
PC and neutral parameter digests after every update. Active gating increased
binary cross-entropy in **all 12** main paired comparisons. These are four
endpoints per seed on one stream. The monitor records dense products and
checkpoint trajectories. It does not attest per-update row bytes, every
chemistry call, per-arm peak memory or instruction counts.

The [BP work limit](coupled-attribution.md#can-rescheduling-alone-match-both-costs)
still applies. BP uses 48 rows at matched exposure and 152 at matched dense
work. The deeper comparison under [P2.6a](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/29)
remains open, including broader costs and attribution. The gate comparison
supports no claim that the active mechanism helped.

## State and supported scope

`get_chemical_state()` and `get_plasticity_state()` return detached vectors;
`wake_updates` counts completed wakes. Inherited parameter snapshots are detached.
`restore_parameters` restores parameters only and preserves chemistry/counters;
it is not a complete CPC checkpoint or a runtime/budget reset.
For complete compatible in-memory continuation, use the versioned
`snapshot_state()`/`restore_state()` ports described in the
[coupled runtime adapter guide](coupled-learner-ports.md). They include chemistry,
gates and wake counts while leaving runtime budgets and permissions external.

This implementation supports coupled binary **wake training only**. Replay,
sleep, structural adaptation, reward modulation, dual chemistry and durable
restore are not implemented. Owned native runtime adapters are now available
through the guide above. There are no placeholder sleep
operations or aliases presented as complete algorithms. Existing shallow legacy
neutrality remains the separate ADR-0023 scope.

## Structure and checks

```text
src/core/coupled_predictive_coding.py          shared inference/validated update
src/core/coupled_circadian_predictive_coding.py basic gate and neutral preset
tests/test_coupled_neutral_control.py          independent 1/2/4-layer parity
tests/test_coupled_circadian_state.py          chemistry/config/failure behavior
```

Run the affected math and learner checks:

```powershell
python -m pytest -q tests/test_coupled_energy.py tests/test_coupled_predictive_coding.py tests/test_coupled_neutral_control.py tests/test_coupled_circadian_state.py
```

Tests use fixed synthetic training batches and declared seeds. No held-out final
data, scoring, hyperparameter selection, comparative experiment or sweep is
needed to establish this software parity. R1.1 reproduction, R1.4 scaling, R1.6
structural changes and R1.7 comparative evaluation retain their separate gates.
