# When does a signal reach the next unit?

A pulse already present in integration unit seven at tick zero reaches unit
zero at tick one, two or three, depending on the chosen transmission delay.
The self-link always responds at tick one. This control changes how old a
source value is when a forward link reads it.

[DelayCircuit](../src/adapters/line_circuit_delay.py) implements the
[Circuit interface](../src/adapters/line_sensorimotor.py#L64-L94). It uses
the same eight integrators, 16 positive recurrent links, sensory weights
and four commands as the [fixed ring](../src/adapters/line_sensorimotor.py#L97-L124).
Choose `extra_ticks` once at construction. The literal Python integers 0, 1
and 2 are accepted. Zero calls the original structured transition directly.

## One observation, one update

Let `h[t]` be the eight values **after** observation `x[t]`. Source `i` connects
to itself with weight 0.72 and to `(i+1) mod 8` with weight 0.12. At tick `t`,
destination `j` adds the following terms before tanh.

- Its current sensory drive from `tanh(x[t]) @ sensory`.
- Its immediate self feedback `0.72 × h[t−1, j]`.
- The preceding unit's forward signal `0.12 × h[t−1−d, (j−1) mod 8]`,
  where `d` is the extra delay.

The four commands use `tanh(h[t] @ command)`. The register advances **after**
both terms have read their old values. The delay never postpones the sensory
drive, command map or motor score. A pulse applied as an observation must first
be encoded into a state. Count the forward wait from that state.

The caller holds one flat float64 array. After tick `t` its consecutive
eight-value rows contain `h[t], h[t−1], …, h[t−d]`. Reset supplies independent
zeros for every row, including prehistory. Keep one array per episode and pass
the returned state into the next call. Branching from an earlier state or
interleaving two callers on the same adapter keeps their histories separate.
There is no shared write pointer.

```python
from src.adapters.line_circuit_delay import DelayCircuit

circuit = DelayCircuit(extra_ticks=2)
prior = circuit.reset()
state, intent = circuit.advance((0.125, 0.0, -0.25), prior)
current = state[:8]
previous = state[8:16]
oldest = state[16:24]
```

Inputs use the existing three-scalar tuple. Invalid sizes, nonfinite observations
or values, states outside [−1, 1] and non-float64 state arrays fail before
advancement. The caller's state stays untouched. A fresh command vector
contains four numbers at every setting.

## What the extra ticks cost

Pass a finite float64 vector of four motor coefficients and a bias to
`receipt(weights)`. Each active edge belongs to one source age. The eight
self-links and eight forward links count once each, including the wraparound.

| Extra ticks | Active links by age in ticks | Current | Older rows | Total state | Old bytes copied per tick |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 16 at age 1 | 64 B | 0 B | 64 B | 0 B |
| 1 | 8 at age 1 and 8 at age 2 | 64 B | 64 B | 128 B | 64 B |
| 2 | 8 at age 1 and 8 at age 3 | 64 B | 128 B | 192 B | 128 B |

All three choices retain the same 960 bytes of dense sensory, recurrent and
command coefficients and account for a further 40 bytes in the caller's
motor head. The implementation reads the original ring diagonal and its
forward links directly. A successful delayed update copies `8d` old scalars
into the returned register and writes eight new values. The input and output
registers can coexist. The table counts one register and logical copy payload.
It excludes intermediate vectors, command storage, Python object overhead,
runtime, physical memory traffic and latency.

## What the stability check establishes

For a finite observation the sensory tanh bounds each encoded component by
one in magnitude. The sensory columns have absolute sum at most one. Any
legal current state and history therefore give a preactivation magnitude at
most `1 + 0.72 + 0.12 = 1.84`. Tanh keeps new integration and command values
within [−1, 1]. Copying prior rows preserves that interval.

Consider two registers with the same observations and let `M` be their maximum
absolute difference over every row and unit before a tick. Tanh has slope
at most one, so each new current value differs by at most `0.84 M` in exact
arithmetic. Copied rows can still differ by `M`. The register gap cannot
increase in one tick. After `d+1` common updates all original rows have
expired and the entire gap is at most `0.84 M`. This bound depends on the
inputs agreeing throughout the window. Action feedback can break that condition.

Run the [synthetic software tests](../tests/test_line_circuit_delay.py) with

```powershell
python -B -m pytest -q -p no:cacheprovider tests/test_line_circuit_delay.py
```

The tests compare each component to an explicit equation within absolute and
relative tolerance `1e-12`, check a pulse at both ends of the ring and require
exact agreement for the zero-extra-tick control. Further checks cover rejection,
history order, branch isolation, reset, payloads and finite extreme inputs.

## How to interpret this control

In the [original task](sensorimotor-reference.md), the simulator withholds
actions for a chosen number of observations after the cue. The
[rate comparison](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/570#issuecomment-7396571076)
changed the integration rate. Slowing cue units increased isolated cue contrast
but failed to improve closed-loop results at 12 or 16 passive ticks. The
[sign controls](line-circuit-signs.md) change polarity. These mechanisms stay
separate here.

The register holds past activity at full precision for longer, increasing
state capacity while changing transmission timing. A future behavioral
comparison would need to control that capacity, disclose how startup zeros
affect short episodes, and preserve both successful and failed cases. The
tick is a numerical observation interval. It carries no measured biological
conduction time. [This software check](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/814)
supplies no behavioral outcome, learning benefit, or empirical scaling
evidence for [R9.3](https://github.com/OptimumAF/Circadian-Predictive-Coding/issues/28).
