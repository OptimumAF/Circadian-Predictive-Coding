# How does the ring respond when activity leaves its target?

If the eight integrators stay quiet, a bounded correction increases the gain
applied to the next input. Strong activity reduces that gain. Even the largest
allowed gain cannot produce activity from a zero state with zero input.
This gives a simple case where the target is unreachable.

[ActivityCircuit](../src/adapters/line_circuit_homeostasis.py) exposes one
numerical negative feedback rule on the existing [H8 ring](sensorimotor-reference.md).
The reference already limits each unit with tanh. The additional question is
whether the **observed mean absolute activity** should influence the next
transition. The separate [sleep-time weight adjustment](../src/core/circadian_predictive_coding.py#L2039-L2068)
modifies parameter norms during sleep. This control leaves all coefficients fixed.

## Matched state and an exact reference

Choose one placement of the feedback path when constructing the
[circuit port](../src/adapters/line_sensorimotor.py#L64-L94).

| Mode | Uses gain | Tracks the correction | State after reset |
| --- | --- | --- | --- |
| `shadow` | Always 1 | Yes, independently in its own state | Nine zeros |
| `feedback` | 1 plus the previous correction | Yes, from the resulting activity | Nine zeros |

Both modes use the same three sensory values, eight recurrent integrators,
four commands and existing five-coefficient motor readout boundary. In shadow
mode the stored correction never reaches the drive. The adapter delegates the
hidden update and commands directly to the structured reference. Its eight
integration values and four commands exactly match that reference for the
same valid state and observation. Feedback delegates to the same path whenever
the entering correction is zero, including the first tick after reset.

The [existing command and integration maps](../src/adapters/line_sensorimotor.py#L97-L124)
fix the order of operations. Given the old integration row `h`, old correction
`a` and public observation `x`, perform these operations once per observation.

```text
drive           = tanh(x) @ sensory + h @ recurrent
gain            = 1 in shadow mode, 1 + a in feedback mode
next_hidden     = tanh(gain × drive)
intent          = tanh(next_hidden @ command)
activity        = sum(abs(next_hidden)) / 8
next_correction = clip(a + (0.25 − activity) / 16, −0.125, +0.125)
```

Measure magnitude because opposing signs can cancel in a signed mean. Below
0.25 the next adjustment moves upward. Above 0.25 it moves downward. At 0.25
the controller holds its setting. The last line clips the accumulator itself.
Further pressure into a limit leaves no hidden excess to unwind. The first
opposing error can move the accumulator inward, subject to rounding. The
current command uses only the eight new integrator values. The following
observation is the earliest time that the new adjustment can affect the
forward calculation. Both modes use their own resulting activity, so their
corrections may diverge once the applied gains differ.

## Reset, branch and inspect

```python
from src.adapters.line_circuit_homeostasis import ActivityCircuit

circuit = ActivityCircuit("feedback")
prior = circuit.reset()
state, intent = circuit.advance((0.25, -0.375, 0.75), prior)
hidden, adjustment = state[:8], state[8]
reading = circuit.activity(state)
```

Observations use three finite Python float or int values or NumPy float64
scalars in a tuple. The caller owns a flat vector of nine float64 values. The first eight lie in
[−1, 1], and the ninth lies in [−0.125, 0.125]. Pass each returned vector to
its own successor. Reset clears the integrators and the correction. Independent
resets and branches from the same old vector can coexist. No circuit-owned
counter or feedback state crosses branches.

`activity(state)` returns the mean absolute activity of the supplied row,
its stored correction, whether the correction equals either limit, and the
gain that would apply next. A value at a limit does not establish clipping
on the latest update. To count discarded overshoot, retain the previous
correction and compare the unclipped proposal with the interval. The reset
row itself counts as zero activity without applying an update. Supplying
a malformed, nonfinite or out-of-range state, or a malformed or nonfinite
three-scalar observation, fails before an update. The caller's prior stays
intact.

The port's `receipt(weights)` accepts a finite float64 vector of length five.
Each mode carries 64 bytes of integrators and eight bytes of controller state.
Both expose the same 960 bytes of fixed sensory, recurrent and command
matrices plus 40 bytes for the motor head. Each tick reduces eight magnitudes
and clips one scalar. Applying a non-unit gain also scales eight drives. This
is logical array and operation accounting. Python objects, temporaries,
latency and process memory would need separate measurements.

## Numerical limits

Each input passes through tanh before projection. The largest absolute sensory
column sum is one. The recurrent column sums in magnitude are each
`0.72 + 0.12 = 0.84`. Admitted drive components therefore have magnitude at
most 1.84. Feedback gain lies between 0.875 and 1.125, bounding the scaled
drive by 2.07. Tanh bounds both hidden and command values by one. Since
activity lies in [0, 1], the proposed correction increment lies between
−3/64 and +1/64. Clipping bounds every stored correction.

For fixed incoming drive, increasing the positive gain can only increase or
preserve each `abs(tanh(gain × drive[j]))`. This explains the direction of
feedback. With identical observations **and identical entering gain**, two
integration rows differ after one step by at most `1.125 × 0.84 = 0.945`
times their earlier maximum component difference in exact arithmetic. The
shadow bound is 0.84. With different controller values the feedback case
also admits an extra `1.84 × abs(a₁ − a₂)` term. The combined state can retain
a difference in correction even at identical zero activity. This rules out
a general strict contraction claim for the full nine-value update.

The [literal numerical checks](../tests/test_line_circuit_homeostasis.py)
verify the equations, exact reference, update order, both saturation limits,
release on a reversed error, reset isolation, extreme finite values and refusal
paths. They use component tolerances of 1e−12 for algebra and exact equality
for the fixed reference.

```powershell
python -B -m pytest -q -p no:cacheprovider tests/test_line_circuit_homeostasis.py
```

## What remains open

The target, fraction and clipping limits are engineering constants. A shared
activity statistic can conceal individual saturated units. Scaling both sensory
and recurrent drives changes input sensitivity and effective memory together.
The correction stores a compressed history of recent drive, so an observed
task difference could also reflect added usable memory. The shadow trajectory
has equal storage but cannot exploit its own correction. A future comparison
would have to separate these factors, disclose errors and saturation, and
measure closed-loop behavior under a separately authorized protocol after
the G3 and G4 adaptation gates.

The [earlier timing control](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/570#issuecomment-7396571076)
found stronger isolated cue contrast for slow cue units without better goal
success at delays 12 or 16. The activity controller leaves that outcome and
the separate [sign](line-circuit-signs.md) and [transmission](line-circuit-delay.md)
controls intact. [This software increment](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/824)
establishes a bounded update and a matched control. Behavioral usefulness,
convergence to the target, measured biological constants and
[the broader R9 gates](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28)
remain unverified.
